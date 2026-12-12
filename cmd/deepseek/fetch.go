package main

import (
	"context"
	"errors"
	"flag"
	"fmt"

	godeepseek "github.com/ndx-technologies/go-deepseek"
)

const DocShortFetch = "fetch one page and print it as markdown"

func FetchCmd(client godeepseek.Client, ctx context.Context, args []string) error {
	var url string

	fs := flag.NewFlagSet("", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprint(fs.Output(), DocShortFetch, "\n\n")
		fs.PrintDefaults()
	}

	fs.StringVar(&url, "url", "", "page url")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if url == "" {
		return errors.New("cannot fetch: -url is required")
	}

	res, err := client.Fetch(ctx, godeepseek.FetchRequest{URL: url})
	if err != nil {
		return fmt.Errorf("cannot fetch %q: %w", url, err)
	}

	fmt.Printf("%s\n%s\n\n%s\n", res.Title, url, res.Content)

	return nil
}
