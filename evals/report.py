"""Render eval results as a rich console table + a markdown report."""

from rich.console import Console
from rich.table import Table


def print_report(results, stats):
    console = Console()

    # Category summary table
    table = Table(title="ContextPack Accuracy-Preservation Benchmark")
    table.add_column("Category", style="cyan")
    table.add_column("N", justify="right")
    table.add_column("Baseline Acc", justify="right")
    table.add_column("Compressed Acc", justify="right")
    table.add_column("Δ Accuracy", justify="right")
    table.add_column("Avg Compression", justify="right")
    table.add_column("Tokens Saved", justify="right")

    for s in stats:
        delta_str = f"{s.accuracy_delta:+.1%}"
        delta_style = "green" if s.accuracy_delta >= 0 else "red"
        table.add_row(
            s.category, str(s.n),
            f"{s.baseline_accuracy:.1%}",
            f"{s.compressed_accuracy:.1%}",
            f"[{delta_style}]{delta_str}[/{delta_style}]",
            f"{s.avg_compression_pct:.0f}%",
            str(s.total_tokens_saved),
        )

    console.print(table)

    # Overall summary
    total_n = sum(s.n for s in stats)
    overall_base = sum(s.baseline_accuracy * s.n for s in stats) / total_n if total_n else 0
    overall_comp = sum(s.compressed_accuracy * s.n for s in stats) / total_n if total_n else 0
    overall_saved = sum(s.total_tokens_saved for s in stats)
    overall_pct = sum(s.avg_compression_pct * s.n for s in stats) / total_n if total_n else 0

    console.print(f"\n[bold]OVERALL:[/bold] {total_n} cases | "
                  f"Baseline {overall_base:.1%} → Compressed {overall_comp:.1%} "
                  f"(Δ {overall_comp - overall_base:+.1%}) | "
                  f"{overall_pct:.0f}% avg compression | {overall_saved} tokens saved")

    # Verdict
    if overall_comp >= overall_base - 0.02:  # within 2%
        console.print("[bold green]✓ VERDICT: Compression preserves accuracy[/bold green]")
    else:
        console.print("[bold red]✗ VERDICT: Compression degrades accuracy — investigate[/bold red]")


def save_markdown_report(results, stats, path="evals/RESULTS.md"):
    """Save a markdown version of the report."""
    lines = ["# ContextPack Accuracy-Preservation Benchmark\n"]
    lines.append("| Category | N | Baseline | Compressed | Δ | Compression | Saved |")
    lines.append("|---|---|---|---|---|---|---|")
    for s in stats:
        lines.append(f"| {s.category} | {s.n} | {s.baseline_accuracy:.0%} | "
                     f"{s.compressed_accuracy:.0%} | {s.accuracy_delta:+.0%} | "
                     f"{s.avg_compression_pct:.0f}% | {s.total_tokens_saved} |")

    total_n = sum(s.n for s in stats)
    overall_saved = sum(s.total_tokens_saved for s in stats)
    overall_base = sum(s.baseline_accuracy * s.n for s in stats) / total_n if total_n else 0
    overall_comp = sum(s.compressed_accuracy * s.n for s in stats) / total_n if total_n else 0
    lines.append(
        f"\n**Total: {total_n} cases, {overall_saved} tokens saved** "
        f"(baseline {overall_base:.0%} → compressed {overall_comp:.0%}, "
        f"Δ {overall_comp - overall_base:+.0%})\n"
    )

    # Per-case detail for auditing which compressions are safe vs break answers.
    if results:
        lines.append("## Per-case detail\n")
        lines.append("| Case | Category | Baseline | Compressed | Saved | Compression |")
        lines.append("|---|---|---|---|---|---|")
        for r in results:
            b = "✓" if r.baseline_correct else "✗"
            c = "✓" if r.compressed_correct else "✗"
            lines.append(
                f"| {r.case_id} | {r.category} | {b} | {c} | "
                f"{r.tokens_saved} | {r.compression_pct:.0f}% |"
            )
        lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))
