//! 訓練速度：原本一列一列算的寫法 vs 現在同一題的候選並排算（2026-12-21）。也檢查兩種寫法訓練出來的權重一個位元都不差。
//! 用法：cargo run --release --example train_speed -p fincial-nn [-- 題數 輪數]
use std::time::Instant;

use fincial_nn::{Act, Adam, Grads, Group, Mlp, Rng, TrainConfig, train_listwise_from};

/// 2026-12-21 以前的前向（照抄）
fn old_trace(net: &Mlp, x: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut zs = Vec::with_capacity(net.layers.len());
    let mut acts = Vec::with_capacity(net.layers.len() + 1);
    acts.push(x.to_vec());
    for l in &net.layers {
        let input: &Vec<f64> = acts.last().expect("至少有輸入");
        let z: Vec<f64> = (0..l.n_out).map(|o| l.b[o] + l.w[o * l.n_in..(o + 1) * l.n_in].iter().zip(input).map(|(w, x)| w * x).sum::<f64>()).collect();
        let a: Vec<f64> = z.iter().map(|&v| l.act.apply(v)).collect();
        zs.push(z);
        acts.push(a);
    }
    (zs, acts)
}

/// 2026-12-21 以前的反向（照抄）
fn old_backward(net: &Mlp, zs: &[Vec<f64>], acts: &[Vec<f64>], dout: &[f64], g: &mut Grads) {
    let last = net.layers.len() - 1;
    let mut delta: Vec<f64> = dout.iter().enumerate().map(|(o, d)| d * net.layers[last].act.deriv(zs[last][o], acts[last + 1][o])).collect();
    for l in (0..net.layers.len()).rev() {
        let layer = &net.layers[l];
        let input = &acts[l];
        for o in 0..layer.n_out {
            g.b[l][o] += delta[o];
            let row = &mut g.w[l][o * layer.n_in..(o + 1) * layer.n_in];
            for (gw, x) in row.iter_mut().zip(input) {
                *gw += delta[o] * x;
            }
        }
        if l > 0 {
            let prev = &net.layers[l - 1];
            delta = (0..layer.n_in)
                .map(|i| {
                    let s: f64 = (0..layer.n_out).map(|o| layer.w[o * layer.n_in + i] * delta[o]).sum();
                    s * prev.act.deriv(zs[l - 1][i], acts[l][i])
                })
                .collect();
        }
    }
}

/// 2026-12-21 以前的訓練（照抄：每題每輪把特徵寫進 buf，再一列一列算）
fn old_train(net: &mut Mlp, groups: &[Group], cfg: TrainConfig) -> Vec<f64> {
    let n_in = net.n_in().max(1);
    let mut opt = Adam::new(net, cfg.lr, cfg.wd);
    let n = groups.iter().map(|g| g.w).sum::<f64>().max(1e-12);
    let mut hist = Vec::new();
    let mut buf: Vec<f64> = Vec::new();
    for _ in 0..cfg.epochs {
        let mut g = net.zero_grads();
        let total: f64 = groups
            .iter()
            .map(|grp| {
                buf.clear();
                for row in &grp.x {
                    buf.extend_from_slice(row);
                }
                let traces: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = buf.chunks_exact(n_in).map(|x| old_trace(net, x)).collect();
                let s: Vec<f64> = traces.iter().map(|t| t.1.last().expect("有輸出")[0]).collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = s.iter().map(|v| (v - m).exp()).sum();
                let loss = -(s[grp.pos] - m - z.ln());
                for (i, t) in traces.iter().enumerate() {
                    let p = (s[i] - m).exp() / z;
                    let d = grp.w * (p - if i == grp.pos { 1.0 } else { 0.0 });
                    old_backward(net, &t.0, &t.1, &[d], &mut g);
                }
                grp.w * loss
            })
            .sum();
        g.scale(1.0 / n);
        opt.step(net, &g);
        hist.push(total / n);
    }
    hist
}

fn bits(n: &Mlp) -> Vec<u64> {
    n.layers.iter().flat_map(|l| l.w.iter().chain(&l.b)).map(|v| v.to_bits()).collect()
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let n_groups = a.first().copied().unwrap_or(2000);
    let epochs = a.get(1).copied().unwrap_or(10);
    let mut rng = Rng::new(20261221);
    // 和 AI 核心差不多的形狀：每題 100 個候選、10 個特徵，錯題權重 2
    let groups: Vec<Group> = (0..n_groups)
        .map(|j| {
            let rows = if j % 7 == 0 { 50 } else { 100 };
            let x: Vec<Vec<f64>> = (0..rows).map(|_| (0..10).map(|_| rng.uniform()).collect()).collect();
            Group { x, pos: (j * 31) % rows, also: Vec::new(), w: if j % 5 == 0 { 2.0 } else { 1.0 } }
        })
        .collect();
    let rows: usize = groups.iter().map(|g| g.x.len()).sum();
    let cfg = TrainConfig { epochs, lr: 0.01, wd: 1e-4 };
    println!("{n_groups} 題、{rows} 個候選、{epochs} 輪（一共算 {:.1} 百萬列）", (rows * epochs) as f64 / 1e6);
    for (name, sizes, acts) in [("隱藏層 12（tanh）", &[10usize, 12, 1][..], &[Act::Tanh, Act::Linear][..]), ("隱藏層 24、8（relu、tanh）", &[10, 24, 8, 1], &[Act::Relu, Act::Tanh, Act::Linear])] {
        let base = Mlp::new(sizes, acts, 7);
        let mut old = base.clone();
        let t = Instant::now();
        let h_old = old_train(&mut old, &groups, cfg);
        let s_old = t.elapsed().as_secs_f64();
        let mut new = base.clone();
        let t = Instant::now();
        let h_new = train_listwise_from(&mut new, groups.as_slice(), cfg);
        let s_new = t.elapsed().as_secs_f64();
        let same = bits(&old) == bits(&new) && h_old.iter().map(|v| v.to_bits()).eq(h_new.iter().map(|v| v.to_bits()));
        println!(
            "{name}：原本 {s_old:.2} 秒（每列 {:.0} 奈秒）、現在 {s_new:.2} 秒（每列 {:.0} 奈秒），快 {:.2} 倍；權重和每輪損失{}",
            s_old * 1e9 / (rows * epochs) as f64,
            s_new * 1e9 / (rows * epochs) as f64,
            s_old / s_new,
            if same { "一個位元都不差" } else { "不一樣！" }
        );
        assert!(same, "兩種寫法結果不一樣");
    }
    // 只算 tanh 要多久（每列 12 次，現在的寫法也省不掉）
    let xs: Vec<f64> = (0..rows).map(|_| rng.normal()).collect();
    let t = Instant::now();
    let mut acc = 0.0;
    for _ in 0..epochs {
        for _ in 0..12 {
            for v in &xs {
                acc += v.tanh();
            }
        }
    }
    let s = t.elapsed().as_secs_f64();
    println!("只算 tanh（每列 12 次）：{s:.2} 秒，每列 {:.0} 奈秒（{acc:.3}）", s * 1e9 / (rows * epochs) as f64);
}
