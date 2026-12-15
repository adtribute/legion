# Legion
A runtime for large scale, highly reliable agentic workloads.

### Components
Legion is intended to consume LLMs through an OpenAI "responses" compatible gateway to generically provide whichever models you're interested in running. This could be a public LLM aggregator such as OpenRouter or a private/enterprise gateway such as Bifrost.

- `core`: shared agent harness fundamentals decoupled from execution
- `drivers/async`: durable, asynchronous batch driver for background work
- `drivers/live`: fast, streamed agent driver to power low-resource hosted chat experiences

---
<p>An open source project by <a href="https://rippit.com"><img src="https://d34m7tjagg72zp.cloudfront.net/images/rippit-logo-dark.svg" height="17" align="absmiddle"></a>. Create and run pipelines on your data in natural language. <a href="https://app.rippit.com/signup">Get started with $100 in free credits</a>.</p>
