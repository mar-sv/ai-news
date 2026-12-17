# Standard-library parsing, and format changes fail loudly

Feeds and pages are parsed with the standard library: RSS and Atom feeds and the Anthropic sitemap with `xml.etree.ElementTree`, Anthropic post pages with `html.parser`, and GitHub trending with a few regular expressions over its HTML. There is no feedparser, BeautifulSoup or lxml. Each Source reads a handful of fields from one known format, so a parser library would add dependencies without making that code shorter or safer. The one non-standard addition is python-dotenv, so secrets can live in a local `.env` file beside the environment variables.

When a page or feed no longer looks as expected (no `<urlset>`, no trending rows, no feed `<item>` or `<entry>`, an API reply of the wrong shape), the Source raises instead of returning nothing. The Source then shows as failed in the Digest footer, so a silent site change can't quietly empty a Source for weeks.

## Considered Options

- feedparser / BeautifulSoup / lxml: rejected, since the fixed formats here don't need them, and they would hide a format change by returning nothing rather than raising.
- Returning no Items when the format changes: rejected, since the footer would then look like a quiet day instead of a broken Source.
