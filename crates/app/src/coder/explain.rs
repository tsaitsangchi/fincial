//! 檢查 Rust 程式時的中文說明表（docs/preregistration/rust_check.md；2026-12-15 在寫考題之前寫好，考完不為了考題補）
//!
//! - [`error_zh`]：編譯錯誤編號（E0382…）
//! - [`lint_zh`]：編譯器的警告和 Clippy 的建議（名稱不含 `clippy::`）
//! - [`syntax_notes`]：程式裡用到的常見寫法，各一句說明（通用的 Rust 規則，不是這段程式量到的）
//! - [`rule_notes`]：固定的提醒（例如 `% 2 == 1` 漏掉負奇數）

/// 編譯錯誤編號的中文說明
const ERRORS: &[(&str, &str)] = &[
    ("E0004", "match 沒有處理到所有可能：補上缺的情況，或加 `_ => …` 接住其他的。"),
    ("E0023", "模式裡的欄位個數和型別定義的不一樣。"),
    ("E0061", "呼叫函式時給的參數個數不對。"),
    ("E0063", "建立結構時少給了欄位。"),
    ("E0106", "回傳值或結構裡的參考少了生命週期標註（例如 `'a`）。"),
    ("E0133", "這個操作要寫在 unsafe 區塊裡。"),
    ("E0255", "use 進來的名稱和自己定義的撞名了。"),
    ("E0277", "型別缺少需要的 trait：例如用 `{}` 印卻沒有實作 Display、要排序卻沒有 Ord、要相加卻沒有 Add。"),
    ("E0282", "編譯器推不出型別：寫明型別，例如 `let v: Vec<i32> = …` 或 `collect::<Vec<_>>()`。"),
    ("E0283", "型別不明確，要標註是哪一個型別。"),
    ("E0308", "型別不合：給的值和需要的型別不一樣（例如要 i32 卻給字串、函式要回傳值卻沒有回傳）。"),
    ("E0369", "這兩個型別不能用這個運算子（例如兩個 String 不能直接相加，要寫 `s1 + &s2`）。"),
    ("E0373", "閉包可能比它借用的變數活得久（常見在開新執行緒）：在閉包前面加 move。"),
    ("E0381", "變數還沒給值就用了。"),
    ("E0382", "用了已經移走（move）的值：值交給別的變數或函式以後，原本的變數就不能再用；要繼續用，可以傳參考（&）或先 `.clone()`。"),
    ("E0384", "不可變的變數不能再給值：宣告時寫 `let mut`。"),
    ("E0412", "找不到這個型別名稱：拼錯，或沒有 use 進來。"),
    ("E0423", "把型別或模組當成值用了（例如少了 `::new()`）。"),
    ("E0424", "方法裡用了 self，但函式沒有 self 參數。"),
    ("E0425", "找不到這個名稱：變數或函式沒有定義、拼錯，或不在能用的範圍裡。"),
    ("E0428", "同一個名稱定義了兩次。"),
    ("E0432", "use 的路徑找不到：拼錯，或用了外部套件（這裡只能用標準函式庫）。"),
    ("E0433", "找不到這個路徑：模組或型別沒有 use 進來，或拼錯。"),
    ("E0434", "函式裡定義的函式不能用外面函式的區域變數：改用閉包。"),
    ("E0499", "同一時間借了兩次可以修改的參考（&mut）：一次只能有一個。"),
    ("E0502", "已經借出參考（&）而且之後還要用的時候，又要修改它：先把參考用完再改，或調整順序。"),
    ("E0503", "值被借用（&mut）的時候又用了它。"),
    ("E0505", "還有人借著的時候，把值移走了。"),
    ("E0506", "還有人借著的時候，改了這個值。"),
    ("E0507", "不能從參考裡把值移出來：改用 `.clone()`，或改用參考。"),
    ("E0515", "回傳了指向函式裡區域變數的參考：函式結束時那個變數就不見了，改成回傳值本身。"),
    ("E0560", "這個結構沒有這個欄位。"),
    ("E0596", "要修改的值不是可變的：變數宣告成 `let mut`，或借用時用 `&mut`。"),
    ("E0597", "借用的值活得不夠久：參考還在用，值已經被丟掉了。"),
    ("E0599", "這個型別沒有這個方法：拼錯、型別不是你以為的那個，或要先 use 某個 trait。"),
    ("E0603", "這個項目是私有的（沒有 pub），外面不能用。"),
    ("E0605", "不能用 as 轉成這個型別。"),
    ("E0608", "這個型別不能用 `[索引]` 取值。"),
    ("E0609", "這個型別沒有這個欄位。"),
    ("E0614", "這個值不能用 `*` 取值（不是參考或指標）。"),
    ("E0615", "把方法當成欄位用了：要加括號呼叫，例如 `v.len()`。"),
    ("E0618", "這不是函式，不能呼叫。"),
    ("E0716", "暫時的值還被借用時就被丟掉了：先用 let 存起來再借。"),
];

/// 編譯器的警告和 Clippy 的建議（名稱不含 `clippy::`）
const LINTS: &[(&str, &str)] = &[
    // 編譯器自己的警告
    ("unused_variables", "這個變數沒有用到：不需要就刪掉，或名稱前面加底線（`_x`）。"),
    ("unused_mut", "這個變數不需要 mut：從來沒有改過它。"),
    ("unused_imports", "use 進來了但沒有用到。"),
    ("dead_code", "這個函式、型別或欄位沒有被用到。"),
    ("unused_assignments", "給的值還沒用到就被蓋掉了。"),
    ("unreachable_code", "這段程式永遠不會執行到。"),
    ("unused_must_use", "這個結果（通常是 Result）沒有處理，可能漏掉錯誤。"),
    ("unused_parens", "多餘的括號。"),
    ("unused_comparisons", "這個比較永遠成立或永遠不成立（例如無號整數 `>= 0`）。"),
    ("non_snake_case", "變數、函式的名稱慣例是小寫加底線（snake_case）。"),
    ("non_camel_case_types", "型別名稱慣例是每個字開頭大寫（CamelCase）。"),
    ("non_upper_case_globals", "常數名稱慣例是全大寫加底線。"),
    ("while_true", "`while true` 寫成 `loop` 比較清楚。"),
    ("arithmetic_overflow", "這個算式一定會溢位（超出型別的範圍）。"),
    ("unconditional_panic", "這裡一定會 panic（例如固定的索引超出範圍、除以 0）。"),
    ("overflowing_literals", "這個數字超出型別能放的範圍。"),
    ("unused_variables_in_pattern", "模式裡的變數沒有用到。"),
    // Clippy（一般）
    ("absurd_extreme_comparisons", "這個比較永遠成立或永遠不成立（和型別的最大、最小值比）。"),
    ("assign_op_pattern", "`a = a + b` 可以寫成 `a += b`。"),
    ("bool_comparison", "和 true／false 比較是多餘的：`if x == true` 直接寫 `if x`。"),
    ("char_lit_as_u8", "`'a' as u8` 可以寫成 `b'a'`。"),
    ("clone_on_copy", "Copy 型別（整數、浮點數…）不需要 `.clone()`，直接用就會複製。"),
    ("collapsible_else_if", "`else { if … }` 可以寫成 `else if …`。"),
    ("collapsible_if", "兩層 if 可以合成一個：`if a && b`。"),
    ("comparison_chain", "一連串 `if a > b … else if a < b … else` 可以用 `match a.cmp(&b)`。"),
    ("erasing_op", "這個運算結果一定是 0（例如 `x * 0`）。"),
    ("expect_fun_call", "`.expect(&format!(…))` 不管有沒有錯都會先把字串做出來；改成 `.unwrap_or_else(|| panic!(…))`。"),
    ("explicit_counter_loop", "自己用變數計數，可以改用 `.enumerate()`。"),
    ("extra_unused_lifetimes", "多餘的生命週期參數。"),
    ("filter_map_identity", "多餘的 `.filter_map(|x| x)`，用 `.flatten()`。"),
    ("identity_op", "多餘的運算（例如 `x + 0`、`x * 1`）。"),
    ("int_plus_one", "`x >= y + 1` 可以寫成 `x > y`。"),
    ("into_iter_on_ref", "對參考用 `.into_iter()` 其實就是 `.iter()`，直接寫 `.iter()` 比較清楚。"),
    ("iter_cloned_collect", "`.iter().cloned().collect()` 可以寫成 `.to_vec()`。"),
    ("iter_nth_zero", "`.nth(0)` 寫成 `.next()`。"),
    ("len_without_is_empty", "有 `len()` 的型別，也該有 `is_empty()`。"),
    ("len_zero", "判斷是不是空的，用 `.is_empty()` 比 `.len() == 0` 清楚。"),
    ("let_and_return", "先存進變數再馬上回傳是多餘的，直接回傳那個算式。"),
    ("manual_abs_diff", "兩個數相減取絕對值，可以寫成 `a.abs_diff(b)`。"),
    ("manual_div_ceil", "`(a + b - 1) / b` 可以寫成 `a.div_ceil(b)`。"),
    ("manual_filter", "這個 match 可以寫成 `.filter(…)`。"),
    ("manual_flatten", "迴圈裡用 `if let Some` 跳過 None，可以先 `.flatten()`。"),
    ("manual_is_multiple_of", "`x % n == 0` 可以寫成 `x.is_multiple_of(n)`（無號整數）。"),
    ("manual_map", "這個 match 可以寫成 `.map(…)`。"),
    ("manual_memcpy", "用迴圈一個一個複製，可以改成 `copy_from_slice`。"),
    ("manual_range_contains", "`x >= a && x < b` 可以寫成 `(a..b).contains(&x)`。"),
    ("map_identity", "多餘的 `.map(|x| x)`。"),
    ("match_like_matches_macro", "這種回傳 true／false 的 match 可以用 `matches!(…)` 寫得更短。"),
    ("needless_bool", "`if x { true } else { false }` 直接寫 `x`。"),
    ("needless_borrow", "多餘的 `&`：這裡本來就會自動借用。"),
    ("needless_collect", "收集成集合後只拿來算個數或跑一次，不用先 collect。"),
    ("needless_late_init", "先宣告、後給值的變數，可以宣告時直接給值。"),
    ("needless_lifetimes", "這裡的生命週期標註可以省略，編譯器會自己推。"),
    ("needless_question_mark", "`Ok(x?)` 是多餘的，直接回傳 `x`。"),
    ("needless_range_loop", "用索引跑迴圈（`for i in 0..v.len()`）可以改成直接跑元素：`for x in &v`；要索引時用 `.iter().enumerate()`。"),
    ("needless_return", "函式最後一行可以直接寫值，不用寫 return。"),
    ("neg_multiply", "`x * -1` 寫成 `-x`。"),
    ("new_without_default", "沒有參數的 `new()`，也實作 Default 比較方便。"),
    ("nonminimal_bool", "這個布林算式可以化簡。"),
    ("op_ref", "運算時多餘的 `&`。"),
    ("or_fun_call", "`.unwrap_or(函式呼叫)` 不管需不需要都會先呼叫；改成 `.unwrap_or_else(|| …)` 只在需要時算。"),
    ("precedence", "運算子的先後順序容易看錯，加括號比較清楚。"),
    ("print_literal", "文字可以直接寫進格式字串，不用當成參數。"),
    ("println_empty_string", "`println!(\"\")` 寫成 `println!()`。"),
    ("ptr_arg", "參數寫 `&Vec<T>` 不如寫 `&[T]`（切片）：Vec、陣列都能傳，更通用。"),
    ("question_mark", "這段處理錯誤的 if let／match 可以用 `?` 寫得更短。"),
    ("redundant_closure", "閉包只是把參數轉交給函式時，可以直接寫函式名稱，例如 `.map(f)`。"),
    ("redundant_field_names", "欄位名稱和變數同名時可以簡寫：`Point { x, y }`。"),
    ("redundant_pattern_matching", "`if let Some(_) = x` 可以寫成 `if x.is_some()`。"),
    ("redundant_static_lifetimes", "const、static 的參考不用寫 `'static`。"),
    ("single_char_add_str", "加一個字的字串（`push_str(\"a\")`）改用 `push('a')`。"),
    ("single_match", "只處理一種情況的 match 可以改成 `if let`。"),
    ("string_lit_as_bytes", "`\"abc\".as_bytes()` 可以寫成 `b\"abc\"`。"),
    ("toplevel_ref_arg", "`let ref x = …` 寫成 `let x = &…`。"),
    ("unnecessary_to_owned", "多餘的 `.to_owned()`／`.to_string()`，直接用參考就好。"),
    ("unnecessary_unwrap", "先檢查 `is_some()` 再 `unwrap()`，可以改用 `if let Some(x)`。"),
    ("unused_unit", "多餘的 `-> ()`。"),
    ("unwrap_or_default", "`.unwrap_or(Vec::new())` 這類可以寫成 `.unwrap_or_default()`。"),
    ("useless_conversion", "多餘的轉換（例如把 String 再轉成 String）。"),
    ("useless_format", "`format!(\"{}\", s)` 只是複製字串，用 `s.to_string()`。"),
    ("useless_vec", "不需要用 `vec!` 建 Vec，陣列就夠了：`[1, 2, 3]`。"),
    ("vec_init_then_push", "先建空的 Vec 再一個一個 push，可以直接寫 `vec![…]`。"),
    ("while_let_loop", "loop 加 match 可以寫成 `while let`。"),
    ("while_let_on_iterator", "`while let Some(x) = iter.next()` 可以寫成 `for x in iter`。"),
    ("zero_prefixed_literal", "數字前面多寫 0 容易被當成八進位；Rust 的八進位要寫 `0o`。"),
    // Clippy pedantic（比較嚴格的風格建議）
    ("cast_lossless", "不會失真的轉型可以用 From，例如 `i64::from(x)`，比 `as` 安全。"),
    ("cast_possible_truncation", "用 as 從大的型別轉成小的，可能被截掉（例如 i64 轉 i32）。"),
    ("cast_possible_wrap", "用 as 把無號數轉成有號數，太大的數會變成負的。"),
    ("cast_precision_loss", "用 as 把整數轉成浮點數，太大的數會失去精確度。"),
    ("cast_sign_loss", "用 as 把有號數轉成無號數，負數會變成很大的數。"),
    ("cloned_instead_of_copied", "元素是 Copy 型別（整數、浮點數…）時，用 `.copied()` 代替 `.cloned()`，意思更清楚。"),
    ("default_trait_access", "`Default::default()` 寫成具體的型別，例如 `Vec::default()`。"),
    ("doc_markdown", "說明文件裡的程式名稱要用反引號包起來。"),
    ("explicit_deref_methods", "`.deref()` 直接寫 `*`。"),
    ("explicit_into_iter_loop", "`for x in v.into_iter()` 可以寫成 `for x in v`。"),
    ("explicit_iter_loop", "`for x in v.iter()` 可以寫成 `for x in &v`。"),
    ("float_cmp", "浮點數不要用 `==` 比，要看差距夠不夠小（例如 `(a - b).abs() < 1e-9`）。"),
    ("if_not_else", "`if !x { … } else { … }` 把兩邊對調比較好讀。"),
    ("implicit_clone", "用 `.to_vec()`、`.to_owned()` 複製時，直接寫 `.clone()` 比較清楚。"),
    ("inefficient_to_string", "對 `&&str` 用 `.to_string()` 比較慢，先取值再轉。"),
    ("items_after_statements", "函式裡在敘述之後才定義函式或結構，讀起來比較亂；放到最前面。"),
    ("manual_assert", "`if 條件 { panic!(…) }` 可以寫成 `assert!(…)`。"),
    ("manual_let_else", "這個 match 可以寫成 `let … else`。"),
    ("many_single_char_names", "太多一個字母的變數名稱，不容易看懂。"),
    ("map_unwrap_or", "`.map(…).unwrap_or(…)` 可以寫成 `.map_or(…, …)`。"),
    ("match_bool", "對 bool 用 match 不如用 if。"),
    ("missing_errors_doc", "回傳 Result 的公開函式，說明文件要寫什麼時候會出錯（`# Errors`）。"),
    ("missing_panics_doc", "可能 panic 的公開函式，說明文件要寫什麼時候會 panic（`# Panics`）。"),
    ("module_name_repetitions", "名稱裡重複了模組的名稱。"),
    ("must_use_candidate", "這個函式只回傳值、沒有別的作用，可以加 `#[must_use]`：呼叫的人忘了用結果時編譯器會提醒（風格建議）。"),
    ("needless_continue", "多餘的 continue。"),
    ("needless_pass_by_value", "參數拿走了值（例如 String、Vec）但只是讀，改成參考（`&str`、`&[T]`）比較好。"),
    ("range_plus_one", "`a..(b + 1)` 寫成 `a..=b`。"),
    ("redundant_closure_for_method_calls", "閉包只是呼叫一個方法時，可以直接寫方法的路徑，例如 `.map(String::len)`。"),
    ("redundant_else", "if 裡面已經 return 了，後面的 else 是多餘的。"),
    ("return_self_not_must_use", "回傳 Self 的方法可以加 `#[must_use]`。"),
    ("semicolon_if_nothing_returned", "不回傳值的最後一行，加上分號比較一致。"),
    ("similar_names", "兩個變數名稱太像，容易看錯。"),
    ("single_char_pattern", "只有一個字的字串樣式（`\"a\"`）改用字元（`'a'`），比較快。"),
    ("stable_sort_primitive", "整數這類排序用 `.sort_unstable()` 比較快，結果一樣。"),
    ("trivially_copy_pass_by_ref", "很小的 Copy 型別直接傳值，比傳參考快。"),
    ("uninlined_format_args", "`println!`、`format!` 可以把變數直接寫進大括號裡，例如 `{x}`、`{v:?}`。"),
    ("unnecessary_wraps", "函式一定回傳 Some／Ok，不需要包成 Option／Result。"),
    ("unnested_or_patterns", "`Some(1) | Some(2)` 可以寫成 `Some(1 | 2)`。"),
    ("unreadable_literal", "很長的數字可以用底線分隔，例如 `1_000_000`。"),
];

/// 常見寫法（程式碼裡找得到其中一個字串就說明；字串、註解裡的不算）
const SYNTAX: &[(&[&str], &str)] = &[
    (&[".iter()"], "`.iter()`：借用每個元素，給的是參考（`&T`），原本的集合之後還能用。"),
    (&[".iter_mut()"], "`.iter_mut()`：給可以修改的參考（`&mut T`）。"),
    (&[".into_iter()"], "`.into_iter()`：用在 Vec 上會把整個 Vec 交出去、給元素本身（`T`），之後原本的變數不能再用；用在參考上則給參考。"),
    (&["|&&"], "閉包參數寫 `|&&x|`：用模式剝掉兩層參考，x 是值本身（元素要是整數這類 Copy 型別）。`.iter().filter(…)` 常這樣寫：`iter()` 給 `&T`，filter 再把它的參考 `&&T` 交給閉包。"),
    (&[".cloned()"], "`.cloned()`：把 `&T` 複製成 `T`（用 Clone）；T 是整數這類 Copy 型別時，用 `.copied()` 意思更清楚。"),
    (&[".copied()"], "`.copied()`：把 `&T` 複製成 `T`，只能用在 Copy 型別（整數、浮點數、bool、char…）。"),
    (&[".filter("], "`.filter(…)`：只留下條件為 true 的元素；條件拿到的是元素的參考。"),
    (&[".map("], "`.map(…)`：把每個元素換成新的值，不會改原本的集合。"),
    (&[".collect"], "`.collect()`：把迭代器收集成集合；收成什麼看變數或函式回傳的型別（例如 `Vec<i32>`），也可以寫 `collect::<Vec<_>>()`。"),
    (&[": &["], "參數寫 `&[T]`（切片）：傳 `&Vec<T>` 會自動轉成切片，陣列的參考也能傳，比寫 `&Vec<T>` 通用。"),
    (&["&mut "], "`&mut`：可以修改的借用；同一時間只能有一個，而且這時不能有其他參考。"),
    (&["?;", "?)", "?."], "`?`：遇到錯誤（Err）或沒有值（None）就直接從函式回傳，沒問題就拿出裡面的值；函式本身要回傳 Result 或 Option。"),
    (&["match "], "`match`：每一種可能都要處理到，漏掉時編譯不過；用 `_` 接住其他情況。"),
    (&["if let "], "`if let`：只處理符合某一種樣子的情況，例如 `if let Some(x) = …`。"),
    (&["Option<", "Some(", "None"], "Option：可能有值（Some）也可能沒有（None），Rust 用它代替空值。"),
    (&["Result<", "Ok(", "Err("], "Result：成功（Ok）或失敗（Err）；錯誤要處理，不能忽略。"),
    (&[".unwrap()"], "`.unwrap()`：是 None 或 Err 時程式直接停止（panic）；練習可以，正式的程式最好處理錯誤（`?`、`match`、`unwrap_or`）。"),
    (&[".expect("], "`.expect(…)`：和 unwrap 一樣會 panic，但會印出你寫的訊息。"),
    (&["String", "&str"], "`String` 是自己擁有、可以變長的字串；`&str` 是借來看的字串片段，函式參數用 `&str` 最通用。"),
    (&["impl "], "`impl`：幫型別加上方法，或實作某個 trait（例如 `impl Display for …`）。"),
    (&["struct "], "`struct`：自己定義的資料型別，把幾個欄位放在一起。"),
    (&["enum "], "`enum`：值只能是列出的幾種之一，常和 match 一起用。"),
    (&["trait "], "`trait`：定義一組方法，不同型別各自實作（類似其他語言的介面）。"),
    (&["#[derive("], "`#[derive(…)]`：讓編譯器自動幫型別實作常用的 trait（Debug、Clone、PartialEq…）。"),
    (&["Box<"], "`Box<T>`：把值放在堆積上；`Box<dyn Trait>` 常用來放不同型別、但有同一個 trait 的東西。"),
    (&["Rc<", "RefCell<"], "`Rc<T>` 讓幾個地方共用同一個值；`RefCell<T>` 讓你在執行時借出可以修改的參考，借用規則改在執行時檢查（違反會 panic）。"),
    (&["Arc<", "Mutex<"], "`Arc<T>` 是多執行緒也能用的共用；`Mutex<T>` 一次只讓一個執行緒改值，用 `.lock()` 取得。"),
    (&["thread::spawn"], "`thread::spawn`：開新的執行緒；閉包通常要加 move，把要用的值帶進去。"),
    (&["vec!["], "`vec![…]`：建立一個 Vec（可以變長的陣列）。"),
    (&[":?}"], "`{:?}`：用 Debug 格式印出；Vec、Option 這類型別要用它，`{}` 只能印有 Display 的型別。"),
    (&["% 2"], "`%` 是取餘數；Rust 的餘數正負跟著被除數：`-5 % 2` 是 `-1`，`-6 % 2` 是 `0`。判斷偶數用 `n % 2 == 0` 沒問題。"),
    (&[" as "], "`as` 轉型：大轉小會截掉、負數轉成無號數會變很大，不會報錯；要檢查時用 `try_from`。"),
    (&["let mut "], "`let mut`：之後要改值的變數要加 mut；Rust 的變數預設不能改。"),
    (&["#[test]"], "`#[test]`：測試函式，用 `cargo test` 跑；`assert_eq!` 兩邊不相等時測試失敗。"),
];

/// 語法說明最多幾條
pub const SYNTAX_MAX: usize = 8;

/// 錯誤編號的中文說明
pub fn error_zh(code: &str) -> Option<&'static str> {
    ERRORS.iter().find(|(c, _)| *c == code).map(|(_, t)| *t)
}

/// 警告、Clippy 建議的中文說明（名稱可以帶 `clippy::`）
pub fn lint_zh(name: &str) -> Option<&'static str> {
    let n = name.strip_prefix("clippy::").unwrap_or(name);
    LINTS.iter().find(|(c, _)| *c == n).map(|(_, t)| *t)
}

/// 程式裡用到的常見寫法（`code` 要先把字串、註解換成空白：[`super::check::code_only`]），照第一次出現的位置排，最多 [`SYNTAX_MAX`] 條
pub fn syntax_notes(code: &str) -> Vec<&'static str> {
    let mut hits: Vec<(usize, &'static str)> = SYNTAX
        .iter()
        .filter_map(|(needles, text)| {
            needles
                .iter()
                .filter_map(|n| {
                    // `|&&` 已經說了的，`String` 這種短字要是完整的字（前後不是英數字）
                    find_word(code, n)
                })
                .min()
                .map(|at| (at, *text))
        })
        .collect();
    hits.sort_by_key(|h| h.0);
    hits.into_iter().map(|h| h.1).take(SYNTAX_MAX).collect()
}

/// 找字串；開頭、結尾是英數字的，前後不能接英數字（`String` 不算 `MyString`）
fn find_word(code: &str, needle: &str) -> Option<usize> {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let first_word = needle.chars().next().is_some_and(word);
    let last_word = needle.chars().last().is_some_and(word);
    let mut from = 0;
    while let Some(i) = code[from..].find(needle) {
        let at = from + i;
        let before_ok = !first_word || code[..at].chars().next_back().is_none_or(|c| !word(c));
        let after_ok = !last_word || code[at + needle.len()..].chars().next().is_none_or(|c| !word(c));
        if before_ok && after_ok {
            return Some(at);
        }
        from = at + needle.len();
    }
    None
}

/// 固定的提醒（`code` 同樣要先換掉字串、註解）
pub fn rule_notes(code: &str) -> Vec<&'static str> {
    let squeezed: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    let mut out = Vec::new();
    if squeezed.contains("%2==1") {
        out.push("判斷奇數寫成 `n % 2 == 1`：負的奇數（例如 -5）餘數是 -1，會被當成不是奇數；改成 `n % 2 != 0`。");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_have_no_duplicates() {
        for (name, table) in [("errors", ERRORS), ("lints", LINTS)] {
            let mut seen = std::collections::HashSet::new();
            for (k, _) in table {
                assert!(seen.insert(*k), "{name} 重複：{k}");
            }
        }
        assert_eq!(error_zh("E0382").map(|t| t.starts_with("用了已經移走")), Some(true));
        assert!(lint_zh("clippy::cloned_instead_of_copied").is_some() && lint_zh("uninlined_format_args").is_some());
        assert!(lint_zh("clippy::no_such_lint").is_none());
    }

    #[test]
    fn syntax_notes_follow_the_code_order() {
        let code = "fn f(numbers: &[i32]) -> Vec<i32> {\n    numbers.iter().filter(|&&n| n % 2 == 0).cloned().collect()\n}";
        let notes = syntax_notes(code);
        assert!(notes[0].starts_with("參數寫 `&[T]`"), "{notes:?}");
        assert!(notes[1].starts_with("`.iter()`"), "{notes:?}");
        assert!(notes.iter().any(|n| n.starts_with("閉包參數寫 `|&&x|`")));
        assert!(notes.iter().any(|n| n.starts_with("`.cloned()`")));
        // 完整的字才算
        assert!(syntax_notes("struct MyStringy;").iter().all(|n| !n.starts_with("`String`")));
        assert!(rule_notes("if n % 2 == 1 {}").len() == 1 && rule_notes("n % 2 != 0").is_empty());
    }
}
