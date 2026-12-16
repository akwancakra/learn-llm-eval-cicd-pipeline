# API Rate Limits and Quotas (doc_id: api_rate_limits)

API rate limits vary by subscription tier:
- Standard plan: 120 requests per minute per API key, maximum payload size 5 MB.
- Enterprise plan: 1,500 requests per minute per API key, maximum payload size 25 MB, with burst capacity up to 3,000 requests per minute.
Requests exceeding the quota return HTTP 429 Too Many Requests with a Retry-After header.
