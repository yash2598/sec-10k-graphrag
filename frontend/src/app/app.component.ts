// frontend/src/app/app.component.ts
import { CommonModule, JsonPipe } from '@angular/common';
import { Component, OnInit, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import {
  CompanySummary,
  RiskQueryResponse,
} from './models/risk.models';
import { RiskApiService } from './services/risk-api.service';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule, JsonPipe],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit {
  private readonly api = inject(RiskApiService);

  readonly neo4jReady = signal<boolean | null>(null);
  readonly companies = signal<CompanySummary[]>([]);
  readonly selectedTickers = signal<string[]>(['NVDA', 'AMD']);
  readonly fiscalYear = signal<number | null>(2025);
  readonly query = signal<string>(
    'What is the second-order blast radius if ASML EUV lithography shipments halt?'
  );
  readonly loading = signal<boolean>(false);
  readonly errorMessage = signal<string | null>(null);
  readonly result = signal<RiskQueryResponse | null>(null);
  readonly activeTab = signal<'citations' | 'graph' | 'telemetry'>('citations');

  readonly presetQueries = [
    {
      label: 'ASML EUV Contagion',
      tickers: ['NVDA', 'AMD', 'AAPL'],
      query: 'What is the second-order blast radius if ASML EUV lithography shipments halt?',
    },
    {
      label: 'NVDA Foundry Risk',
      tickers: ['NVDA'],
      query: "What are NVIDIA's primary wafer foundry concentration risks disclosed in Item 1A?",
    },
    {
      label: 'Shared Bottleneck',
      tickers: ['NVDA', 'AMD'],
      query: 'Which single supplier represents the highest shared bottleneck across NVDA and AMD?',
    },
  ];

  ngOnInit(): void {
    this.api.checkReadiness().subscribe({
      next: (res) => this.neo4jReady.set(Boolean(res.neo4j_connected)),
      error: () => this.neo4jReady.set(false),
    });

    this.api.getCompanies().subscribe({
      next: (list) => this.companies.set(list),
      error: () => this.companies.set([]),
    });
  }

  toggleTicker(ticker: string): void {
    const current = this.selectedTickers();
    this.selectedTickers.set(
      current.includes(ticker)
        ? current.filter((t) => t !== ticker)
        : [...current, ticker]
    );
  }

  applyPreset(preset: { tickers: string[]; query: string }): void {
    this.selectedTickers.set([...preset.tickers]);
    this.query.set(preset.query);
  }

  runAnalysis(): void {
    this.loading.set(true);
    this.errorMessage.set(null);

    this.api
      .analyzeRisk({
        query: this.query().trim(),
        tickers: this.selectedTickers(),
        fiscal_year: this.fiscalYear(),
      })
      .subscribe({
        next: (response) => {
          this.result.set(response);
          this.loading.set(false);
        },
        error: (err) => {
          this.errorMessage.set(
            err?.error?.detail || 'Failed to reach FastAPI backend at http://localhost:8000.'
          );
          this.loading.set(false);
        },
      });
  }
}