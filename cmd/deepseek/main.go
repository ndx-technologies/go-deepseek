package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"maps"
	"net/http"
	"os"
	"slices"
	"time"

	godeepseek "github.com/ndx-technologies/go-deepseek"
)

const timeout = 90 * time.Second

const doc = `DeepSeek web tools.

deepseek search -q 'best "puff toys" nearby' -n 5
deepseek fetch -url 'https://example.com/...'
`

type command struct {
	docShort string
	run      func(client godeepseek.Client, ctx context.Context, args []string) error
}

var commands = map[string]command{
	"search": {docShort: DocShortSearch, run: SearchCmd},
	"fetch":  {docShort: DocShortFetch, run: FetchCmd},
}

func main() {
	cmdNames := slices.Collect(maps.Keys(commands))
	slices.Sort(cmdNames)

	flag.Usage = func() {
		w := flag.CommandLine.Output()
		fmt.Fprint(w, doc)
		fmt.Fprint(w, "Usage:\n\n")
		for _, name := range cmdNames {
			fmt.Fprintf(w, "  %s — %s\n", name, commands[name].docShort)
		}
	}

	flag.Parse()

	args := flag.Args()
	if len(args) == 0 {
		flag.Usage()
		os.Exit(1)
	}

	token := os.Getenv("DEEPSEEK_TOKEN")
	if token == "" {
		log.Fatalf("DEEPSEEK_TOKEN is missing")
	}

	config := godeepseek.Config{BaseURL: os.Getenv("DEEPSEEK_BASE_URL")}
	config = config.WithDefaults()

	client := godeepseek.Client{
		Config:     config,
		Secrets:    godeepseek.Secrets{Token: token},
		HTTPClient: &http.Client{Timeout: timeout},
	}

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	cmd, ok := commands[args[0]]
	if !ok {
		fmt.Fprintf(os.Stderr, "unknown command: %s\n", args[0])
		flag.Usage()
		os.Exit(1)
	}
	if err := cmd.run(client, ctx, args[1:]); err != nil {
		log.Fatal(err)
	}
}
