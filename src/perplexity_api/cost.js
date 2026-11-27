// Back-of-envelope cost for N tools with the course's assumptions.
const N = Number(process.argv[2] ?? 400);
const px = { requests: N * 4, inTok: N * 1500, outTok: N * 2000 }; // 600k in / 800k out for 400 tools
const perplexity = (px.requests / 1000) * 5 + ((px.inTok + px.outTok) / 1e6) * 1; // sonar: $5/1k req, $1/1M tok
const openai = ((N * 1500) / 1e6) * 1.25 + ((N * 250) / 1e6) * 10; // gpt-5: $1.25 in, $10 out per 1M
console.log({ tools: N, perplexity: +perplexity.toFixed(2), openai: +openai.toFixed(2), total: +(perplexity + openai).toFixed(2) });
