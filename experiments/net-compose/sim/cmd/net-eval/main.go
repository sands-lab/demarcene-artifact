package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"netcompose/baseline"
	"netcompose/candidate"
	"netcompose/pkg/sim"
	"os"
)

func main() {
	mode := flag.String("mode", "candidate", "Evaluation mode: baseline or candidate")
	baseName := flag.String("baseline", "modular_union", "Baseline name when --mode=baseline: ddc_only|ren_over_ddc_naive|modular_union")
	arm := flag.String("arm", "b2_unified", "Experimental arm: b1_survivable|b2_unified|b3_interdomain|ablation_no_corrupt|ablation_no_flood|ablation_no_legacy")
	tier := flag.Int("tier", 0, "Evaluation tier: 0 (fast in-loop) or 1 (held-out)")
	outPath := flag.String("out", "", "Optional file path to write JSON report (defaults to stdout)")
	flag.Parse()

	var factoryFn func() sim.InteriorFactory
	switch *mode {
	case "candidate":
		factoryFn = candidate.NewFactory
	case "baseline":
		switch *baseName {
		case "ddc_only":
			factoryFn = func() sim.InteriorFactory { return baseline.NewDDCOnly() }
		case "ren_over_ddc_naive":
			factoryFn = func() sim.InteriorFactory { return baseline.NewRenOverDDCNaive() }
		case "modular_union":
			factoryFn = func() sim.InteriorFactory { return baseline.NewModularUnion() }
		default:
			fmt.Fprintf(os.Stderr, "unknown baseline %q\n", *baseName)
			os.Exit(2)
		}
	default:
		fmt.Fprintf(os.Stderr, "unknown mode %q\n", *mode)
		os.Exit(2)
	}

	// Independent fresh-per-node swap partner constructor for B3 live interior hot-swap testing
	swapPartnerFn := func() sim.InteriorFactory { return baseline.NewModularUnion() }

	report := sim.RunSuite(factoryFn, swapPartnerFn, *arm, *tier)
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "json marshal error: %v\n", err)
		os.Exit(1)
	}
	data = append(data, '\n')

	if *outPath != "" {
		if err := os.WriteFile(*outPath, data, 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "write report error: %v\n", err)
			os.Exit(1)
		}
	} else {
		_, _ = os.Stdout.Write(data)
	}

	if !report.Passed {
		os.Exit(1)
	}
}
