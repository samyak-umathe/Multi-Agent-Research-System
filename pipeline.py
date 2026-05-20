import time
from httpx import HTTPStatusError
from agents import build_reader_agent , build_search_agent , writer_chain , critic_chain

def invoke_with_retry(runnable, payload, action, retries=3, base_delay=5):
    for attempt in range(1, retries + 1):
        try:
            return runnable.invoke(payload)
        except HTTPStatusError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 429 and attempt < retries:
                print(f"{action} rate limited (429), retrying in {base_delay * attempt}s...")
                time.sleep(base_delay * attempt)
                continue
            raise
        except Exception:
            if attempt < retries:
                time.sleep(base_delay)
                continue
            raise


def run_research_pipeline(topic : str) -> dict:

    state = {}

    try:
        #search agent working 
        print("\n"+" ="*50)
        print("step 1 - search agent is working ...")
        print("="*50)

        search_agent = build_search_agent()
        search_result = invoke_with_retry(
            search_agent,
            {"messages" : [("user", f"Find recent, reliable and detailed information about: {topic}")]},
            "Search Agent",
        )
        state["search_results"] = search_result['messages'][-1].content

        print("\n search result ",state['search_results'])

        #step 2 - reader agent 
        print("\n"+" ="*50)
        print("step 2 - Reader agent is scraping top resources ...")
        print("="*50)

        reader_agent = build_reader_agent()
        reader_result = invoke_with_retry(
            reader_agent,
            {"messages": [("user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{state['search_results'][:800]}"
            )]},
            "Reader Agent",
        )

        state['scraped_content'] = reader_result['messages'][-1].content

        print("\nscraped content: \n", state['scraped_content'])

        #step 3 - writer chain 

        print("\n"+" ="*50)
        print("step 3 - Writer is drafting the report ...")
        print("="*50)

        research_combined = (
            f"SEARCH RESULTS : \n {state['search_results']} \n\n"
            f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
        )

        state["report"] = invoke_with_retry(
            writer_chain,
            {
                "topic" : topic,
                "research" : research_combined
            },
            "Writer Chain",
        )

        print("\n Final Report\n",state['report'])

        #critic report 

        print("\n"+" ="*50)
        print("step 4 - critic is reviewing the report ")
        print("="*50)

        state["feedback"] = invoke_with_retry(
            critic_chain,
            {"report":state['report']},
            "Critic Chain",
        )

        print("\n critic report \n", state['feedback'])

        return state

    except Exception as exc:
        print(f"Pipeline error: {exc}")
        state["error"] = str(exc)
        return state


if __name__ == "__main__":
    topic = input("\n Enter a research topic : ")
    run_research_pipeline(topic)
