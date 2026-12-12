package main

import (
	"context"
	"flag"
	"fmt"

	godeepseek "github.com/ndx-technologies/go-deepseek"
)

const DocShortSearch = "search the web and print titles and urls"

func SearchCmd(client godeepseek.Client, ctx context.Context, args []string) error {
	var (
		query string
		count int
	)

	fs := flag.NewFlagSet("", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprint(fs.Output(), DocShortSearch, "\n\n")
		fs.PrintDefaults()
	}

	fs.StringVar(&query, "q", "", "query, 1-128 characters; supports site:, -site: and a quoted phrase")
	fs.IntVar(&count, "n", 10, "how many results to print, 1-50")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if query == "" {
		return fmt.Errorf("cannot search: -q is required")
	}

	res, err := client.Search(ctx, godeepseek.SearchRequest{Query: query, Count: count})
	if err != nil {
		return fmt.Errorf("cannot search %q: %w", query, err)
	}

	if len(res.Results) == 0 {
		fmt.Printf("no results for %q\n", query)
		return nil
	}

	fmt.Printf("%d results for %q\n", len(res.Results), query)
	for i, r := range res.Results {
		fmt.Printf("\n%d. %s\n", i+1, r.Title)
		fmt.Printf("   %s\n", r.URL)
		if r.Snippet != "" {
			fmt.Printf("   %s\n", r.Snippet)
		}
	}

	return nil
}
