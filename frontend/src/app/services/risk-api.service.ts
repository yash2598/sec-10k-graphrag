import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import {
  CompanySummary,
  HealthResponse,
  RiskQueryRequest,
  RiskQueryResponse,
} from '../models/risk.models';

@Injectable({ providedIn: 'root' })
export class RiskApiService {
  private readonly http = inject(HttpClient);
  private readonly apiBase = 'http://localhost:8000';

  checkReadiness(): Observable<HealthResponse> {
    return this.http.get<HealthResponse>(`${this.apiBase}/ready`);
  }

  getCompanies(): Observable<CompanySummary[]> {
    return this.http.get<CompanySummary[]>(`${this.apiBase}/api/v1/companies`);
  }

  analyzeRisk(payload: RiskQueryRequest): Observable<RiskQueryResponse> {
    return this.http.post<RiskQueryResponse>(
      `${this.apiBase}/api/v1/risk/analyze`,
      payload
    );
  }
}