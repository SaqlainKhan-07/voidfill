from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ColumnReport:
    column: str
    kind: str
    n_missing: int
    pct_missing: float
    skew: float = None
    normal: bool = None
    predictors: list = field(default_factory=list)
    missingness: str = ""
    chosen: str = ""
    reason: str = ""
    scores: list = field(default_factory=list)     # list of CandidateScore
    warnings: list = field(default_factory=list)

    def scores_frame(self):
        rows = [{"method": s.name, "score": s.score, "score_std": s.score_std,
                 "error": s.error, "distribution_gap": s.gap, "failed_rounds": s.n_failed}
                for s in self.scores]
        return pd.DataFrame(rows)


@dataclass
class ImputationReport:
    columns: dict = field(default_factory=dict)
    n_rows: int = 0
    dropped_rows: int = 0
    drop_decision: str = ""
    warnings: list = field(default_factory=list)

    def to_frame(self):
        rows = []
        for r in self.columns.values():
            rows.append({
                "column": r.column, "kind": r.kind, "missing": r.n_missing,
                "missing_%": round(100 * r.pct_missing, 2),
                "skew": None if r.skew is None else round(r.skew, 2),
                "predictors": ", ".join(r.predictors), "method": r.chosen,
                "why": r.reason,
            })
        return pd.DataFrame(rows)

    def __str__(self):
        lines = [f"VoidFill report ({self.n_rows} rows)"]
        if self.drop_decision:
            lines.append(f"  drop rule: {self.drop_decision}")
        for r in self.columns.values():
            lines.append(f"- {r.column} [{r.kind}] {r.n_missing} missing ({100 * r.pct_missing:.1f}%)")
            if r.predictors:
                lines.append(f"    related columns: {', '.join(r.predictors)}")
            lines.append(f"    gaps: {r.missingness}")
            lines.append(f"    method: {r.chosen} - {r.reason}")
            for w in r.warnings:
                lines.append(f"    ! {w}")
        for w in self.warnings:
            lines.append(f"! {w}")
        return "\n".join(lines)
