export interface RiskQueryRequest {
  query: string;
  tickers: string[];
  fiscal_year: number | null;
}

export interface CitationChunk {
  chunk_id: string;
  ticker: string;
  fiscal_year: number;
  section: string;
  text: string;
  rrf_score: number;
  sources: string[];
}

export interface ExecutionTelemetry {
  cypher_query: string;
  cypher_error: string | null;
  retry_count: number;
  graph_degraded: boolean;
  vector_chunk_count: number;
  graph_record_count: number;
  latency_ms: number;
}

export interface RiskQueryResponse {
  request_id: string;
  query: string;
  tickers: string[];
  fiscal_year: number | null;
  synthesis: string;
  citations: CitationChunk[];
  graph_records: Record<string, unknown>[];
  telemetry: ExecutionTelemetry;
}

export interface CompanySummary {
  ticker: string;
  name: string;
  cik: string;
}

export interface HealthResponse {
  status: string;
  neo4j_connected: boolean | null;
  version: string;
}