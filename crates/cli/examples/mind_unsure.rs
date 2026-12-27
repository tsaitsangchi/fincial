//! 「書裡沒有講到，就說不知道」的門檻：每題第一段的意思有多像。只看 A 半的白話題和自己寫的題目（docs/preregistration/library_unsure.md）。
//! 用法：`mind_unsure 資料夾 [--files] 題目檔… > 結果.jsonl`（資料夾的 A 半白話題，加上每個檔一行一題；`--files` 只考檔案裡的）

use std::path::Path;

use fincial_app::library::{self, mind, people};
use serde_json::json;

fn main() -> anyhow::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let only = args.iter().position(|a| a == "--files").map(|k| args.remove(k)).is_some();
    let dir = Path::new(&args[0]);
    let lib = library::library(dir);
    let m = lib.mind.as_ref().expect("還沒有懂意思");
    let all = people::load(dir);
    let mut asks: Vec<(String, String, Option<u32>)> = if only { Vec::new() } else {
        people::usable(&all, &lib.index, &lib.books).into_iter().filter(|(q, _)| q.half == 0).map(|(q, d)| (q.q.clone(), if q.mine { "A半自己寫的" } else { "A半" }.into(), Some(d))).collect()
    };
    for f in &args[1..] {
        let name = Path::new(f).file_stem().unwrap().to_string_lossy().into_owned();
        asks.extend(std::fs::read_to_string(f)?.lines().map(str::trim).filter(|l| !l.is_empty()).map(|l| (l.to_string(), name.clone(), None)));
    }
    eprintln!("{} 題", asks.len());
    let vs = mind::ask_many(&asks.iter().map(|a| a.0.clone()).collect::<Vec<_>>())?;
    for ((q, from, right), v) in asks.iter().zip(&vs) {
        let hits = library::search_in(&lib, q, 5);
        let rows: Vec<_> = hits
            .iter()
            .map(|h| {
                let d = lib.index.doc_of(&h.book, h.passage).unwrap();
                json!({"like": m.like(v, d), "cover": h.coverage, "askable": people::askable(&h.text), "invest": mind::about_investing(&h.text), "right": right.map(|r| r == d),
                    "title": h.title.chars().take(30).collect::<String>(), "text": h.text.chars().take(400).collect::<String>()})
            })
            .collect();
        println!("{}", json!({"q": q, "from": from, "best": m.top(v, 1).first().map(|x| x.1), "hits": rows}));
    }
    mind::dismiss();
    Ok(())
}
