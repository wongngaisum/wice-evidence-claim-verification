# 繁體中文摘要

本輪完成 v3 的離線 Stage A 分析，使用官方 WiCE Dev 349 個 parent claims，所有資料以 `parent_id` 對齊，沒有新增 API 呼叫。完整條件中 L1（大證據池、P1 prompt）最佳：Accuracy 0.748、Macro-F1 0.719；L2 Top-5 為 0.617，L3 鄰近句為 0.681。P2 相比 P1 僅提升約 0.015 Macro-F1，bootstrap 信賴區間跨越 0，顯示 prompt 豐富度在 Top-5 下沒有可靠改善。

L1 相比 L2 的 Macro-F1 差異為 +0.102，10,000 次 paired bootstrap 95% CI 為 [+0.042, +0.159]，McNemar exact p=0.0045。L5 oracle-positive evidence 為 0.701，低於 L1，故 oracle evidence 不是實證上的 performance upper bound。H4/H5/D2H 的 null 是 coverage/safety-gate 問題，必須與有效子集結果分開報告，不能當作普通第四類 label。

新增的 J1–J8 LLM parent aggregation 已完成 protocol、prompt、cache audit 與 runner status scaffold；現有 4,665 個 child cache 都有 rationale，但 cache 沒有獨立保存 subclaim text 或完整 evidence text，需從 presentation/decomposition records join。因沒有明確新增 API 預算，J1–J8 尚未執行，沒有虛構結果。
