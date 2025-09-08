"""Simple CLI runner for Open Deep Research."""

import argparse
import asyncio
import os
import sys
import zoneinfo
from datetime import datetime
from pathlib import Path

from rich.console import Console

from src.configuration import Configuration
from src.deep_researcher import deep_researcher


async def main() -> None:
  """Main function to run the research."""
  console = Console()

  # Parse command line arguments
  parser = argparse.ArgumentParser(description="Run Open Deep Research")
  parser.add_argument(
    "-i", "--input",
    type=str,
    help="Input file containing the research prompt",
  )
  parser.add_argument(
    "-o", "--output",
    type=str,
    help="Output file for the research report",
  )
  parser.add_argument(
    "query",
    nargs="*",
    help="Research query (if not using input file)",
  )

  args = parser.parse_args()

  # Determine the query source
  if args.input:
    # Read from input file
    input_path = Path(args.input)
    if not input_path.exists():
      console.print(f"❌ Input file not found: {args.input}")
      sys.exit(1)

    with open(input_path, encoding="utf-8") as f:
      query = f.read().strip()
    console.print(f"📁 Reading prompt from: {args.input}")
  elif args.query:
    # Use command line arguments
    query = " ".join(args.query)
  else:
    console.print("❌ Please provide either a query as arguments or use -i to specify an input file")
    parser.print_help()
    sys.exit(1)

  max_length = 100
  console.print(f"🔍 Starting research on: {query[:max_length]}{'...' if len(query) > max_length else ''}")
  console.print("⏳ This may take several minutes...")

  try:
    config = Configuration()

    # Convert enum to string value for serialization
    config_dict = config.model_dump()
    if "search_api" in config_dict:
      config_dict["search_api"] = (
        config_dict["search_api"].value
        if hasattr(config_dict["search_api"], "value")
        else config_dict["search_api"]
      )

    result = await deep_researcher.ainvoke(
      {"messages": [{"role": "user", "content": query}]},
      config={"configurable": config_dict},
    )

    # Determine output filename
    if args.output:
      filename = args.output
    else:
      # Generate filename with timestamp
      timezone = os.getenv("AGENT_TIMEZONE")
      timestamp = datetime.now(tz=zoneinfo.ZoneInfo(timezone)).strftime("%Y%m%d_%H%M%S")
      filename = f"research_report_{timestamp}.md"

    # Ensure output directory exists
    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save report
    with open(filename, "w", encoding="utf-8") as f:
      f.write(result["final_report"])

    console.print(f"✅ Research completed! Report saved to: {filename}")

  except Exception as e:
    console.print(f"❌ Unexpected error during research: {e!s}")
    console.print("Please check your configuration and try again.")
    sys.exit(1)


if __name__ == "__main__":
  asyncio.run(main())
