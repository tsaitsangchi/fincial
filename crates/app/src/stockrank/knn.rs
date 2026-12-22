//! 近鄰：在幾十萬個例子裡找最像的 K 個（和現行的形狀比對同樣的量法：形狀 20 點、趨勢、離確認價位多遠 × 權重的平方距離）。
//!
//! 例子先照（趨勢、離確認價位多遠）排好、64 個一塊。從最接近的一塊往兩邊找，整塊都不可能更近時就停，結果和全部比一遍一樣。

use crate::shape::NX;
use crate::stockpath::GAP_W;

/// 比對用的座標數：形狀、趨勢、離確認價位多遠
pub const DIM: usize = NX + 2;
const LANES: usize = 64;

/// 比對用的座標（`shape`：形狀 20 點、趨勢 ×3、離確認價位多遠）
pub fn point(shape: &[f32]) -> [f32; DIM] {
    let mut p = [0.0; DIM];
    p.copy_from_slice(&shape[..DIM]);
    p[DIM - 1] *= GAP_W as f32;
    p
}

struct Block {
    /// 離確認價位多遠（乘過權重）的最小、最大
    lo: f32,
    hi: f32,
    n: usize,
    x: [[f32; LANES]; DIM],
    id: [u32; LANES],
}

/// 同一種趨勢的例子
struct Group {
    trend: f32,
    blocks: Vec<Block>,
}

pub struct Index {
    groups: Vec<Group>,
    len: usize,
}

impl Index {
    /// `items`：（編號, 座標）
    pub fn new(mut items: Vec<(u32, [f32; DIM])>) -> Self {
        let (t, g) = (DIM - 2, DIM - 1);
        items.sort_unstable_by(|a, b| a.1[t].total_cmp(&b.1[t]).then(a.1[g].total_cmp(&b.1[g])).then(a.0.cmp(&b.0)));
        let len = items.len();
        let mut groups: Vec<Group> = Vec::new();
        for same in items.chunk_by(|a, b| a.1[t] == b.1[t]) {
            let blocks = same
                .chunks(LANES)
                .map(|c| {
                    let mut b = Block { lo: c[0].1[g], hi: c[c.len() - 1].1[g], n: c.len(), x: [[0.0; LANES]; DIM], id: [0; LANES] };
                    for (k, (id, p)) in c.iter().enumerate() {
                        b.id[k] = *id;
                        for (row, v) in b.x.iter_mut().zip(p) {
                            row[k] = *v;
                        }
                    }
                    b
                })
                .collect();
            groups.push(Group { trend: same[0].1[t], blocks });
        }
        Self { groups, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 最像的 `k` 個（由近到遠；一樣近的編號小的在前）。`buf` 是重複用的計算空間
    pub fn nearest<'b>(&self, q: &[f32; DIM], k: usize, buf: &'b mut Vec<(f32, u32)>) -> &'b [(f32, u32)] {
        let (t, g) = (DIM - 2, DIM - 1);
        let cmp = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        buf.clear();
        // 每種趨勢從最接近的一塊往左、往右各一個方向：（下一塊, 往右嗎）
        let mut fronts: Vec<(usize, isize, bool)> = Vec::with_capacity(self.groups.len() * 2);
        for (i, gr) in self.groups.iter().enumerate() {
            let p = gr.blocks.partition_point(|b| b.hi < q[g]) as isize;
            fronts.push((i, p, true));
            fronts.push((i, p - 1, false));
        }
        let mut worst = f32::INFINITY;
        loop {
            // 還可能更近的方向裡，最近的一個
            let mut best: Option<(f32, usize)> = None;
            for (f, &(i, p, right)) in fronts.iter().enumerate() {
                let gr = &self.groups[i];
                let Some(b) = usize::try_from(p).ok().and_then(|p| gr.blocks.get(p)) else { continue };
                let gap = if right { (b.lo - q[g]).max(0.0) } else { (q[g] - b.hi).max(0.0) };
                let bound = (gr.trend - q[t]).powi(2) + gap * gap;
                if best.is_none_or(|x| bound < x.0) {
                    best = Some((bound, f));
                }
            }
            let Some((bound, f)) = best else { break };
            if bound > worst {
                break;
            }
            let (i, p, right) = fronts[f];
            let b = &self.groups[i].blocks[p as usize];
            fronts[f].1 += if right { 1 } else { -1 };
            let mut d = [0.0f32; LANES];
            for (row, v) in b.x.iter().zip(q) {
                for (o, x) in d.iter_mut().zip(row) {
                    let e = v - x;
                    *o += e * e;
                }
            }
            for (dist, id) in d[..b.n].iter().zip(&b.id) {
                if *dist <= worst {
                    buf.push((*dist, *id));
                }
            }
            if buf.len() >= k + 16 * LANES {
                buf.select_nth_unstable_by(k - 1, cmp);
                buf.truncate(k);
                worst = buf[k - 1].0;
            }
        }
        buf.sort_unstable_by(cmp);
        buf.truncate(k);
        buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fincial_nn::Rng;

    #[test]
    fn the_same_as_comparing_with_everything() {
        let mut r = Rng::new(9);
        let mut one = || {
            let mut p = [0.0f32; DIM];
            for v in p.iter_mut().take(DIM - 2) {
                // 取到小數一位：會有一樣近的
                *v = ((r.normal() * 10.0).round() / 10.0) as f32;
            }
            p[DIM - 2] = if r.uniform() < 0.6 { 3.0 } else { -3.0 };
            p[DIM - 1] = ((r.normal() * 5.0).round() * 2.0) as f32;
            p
        };
        let items: Vec<(u32, [f32; DIM])> = (0..5000).map(|i| (i, one())).collect();
        let index = Index::new(items.clone());
        assert_eq!(index.len(), 5000);
        let mut buf = Vec::new();
        for k in [1, 200, 3000] {
            for _ in 0..20 {
                let q = one();
                let mut all: Vec<(f32, u32)> = items
                    .iter()
                    .map(|(id, p)| {
                        let mut d = 0.0f32;
                        for (v, x) in q.iter().zip(p) {
                            d += (v - x) * (v - x);
                        }
                        (d, *id)
                    })
                    .collect();
                all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                assert_eq!(index.nearest(&q, k, &mut buf), &all[..k]);
            }
        }
    }

    #[test]
    fn few_examples_are_all_returned() {
        let index = Index::new((0..5).map(|i| (i, [i as f32; DIM])).collect());
        assert_eq!(index.nearest(&[0.0; DIM], 10, &mut Vec::new()).len(), 5);
        assert!(Index::new(Vec::new()).nearest(&[0.0; DIM], 10, &mut Vec::new()).is_empty());
    }
}
