import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertTriangle,
  BarChart3,
  Check,
  Download,
  FileSpreadsheet,
  Loader2,
  PieChart as PieChartIcon,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import { exportAnalyticsExcel } from '../services/api';
import type { AnalyticsPayload, ChartSpec } from '../types/api';

const PIE_COLORS = [
  '#1A73E8',
  '#34A853',
  '#FBBC04',
  '#EA4335',
  '#9334E6',
  '#00ACC1',
  '#F06292',
  '#8D6E63',
];

function formatCompactAxis(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 1_000_000_000) return `${(value / 1_000_000_000).toFixed(1)}B`;
  if (abs >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (abs >= 1_000) return `${(value / 1_000).toFixed(0)}K`;
  return String(value);
}

function formatTooltipMoney(value: unknown, unit: string): string {
  if (value == null) return '—';
  const num = typeof value === 'number' ? value : Number(value);
  if (Number.isNaN(num)) return String(value);
  const formatted = num.toLocaleString('vi-VN');
  return unit ? `${formatted} ${unit}` : formatted;
}

function ChartCard({ chart }: { chart: ChartSpec }) {
  const [chartType, setChartType] = useState<'bar' | 'line' | 'pie'>(chart.chart_type);
  const seriesList =
    chart.series && chart.series.length > 0
      ? chart.series
      : [{ key: 'revenue', label: 'Giá trị', color: '#1A73E8' }];
  const primarySeries = seriesList[0];
  const isMultiSeries = seriesList.length > 1;

  if (!chart.data || chart.data.length === 0) return null;

  return (
    <div className="rounded-2xl border border-[#E1E3E1] bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-2 mb-3">
        <div>
          <h4 className="text-sm font-semibold text-[#1F1F1F]">{chart.title}</h4>
          {chart.subtitle && (
            <p className="text-xs text-[#5F6368] mt-0.5">{chart.subtitle}</p>
          )}
        </div>

        {/* Nút chuyển nhanh kiểu biểu đồ Cột / Đường / Tròn */}
        <div className="inline-flex items-center rounded-full bg-[#F0F4F9] p-0.5 text-[11px] font-medium">
          <button
            type="button"
            onClick={() => setChartType('bar')}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full transition-colors ${
              chartType === 'bar'
                ? 'bg-white text-[#0B57D0] shadow-sm'
                : 'text-[#5F6368] hover:text-[#1F1F1F]'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span>Cột</span>
          </button>
          <button
            type="button"
            onClick={() => setChartType('line')}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full transition-colors ${
              chartType === 'line'
                ? 'bg-white text-[#0B57D0] shadow-sm'
                : 'text-[#5F6368] hover:text-[#1F1F1F]'
            }`}
          >
            <TrendingUp className="w-3.5 h-3.5" />
            <span>Đường</span>
          </button>
          <button
            type="button"
            onClick={() => setChartType('pie')}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full transition-colors ${
              chartType === 'pie'
                ? 'bg-white text-[#0B57D0] shadow-sm'
                : 'text-[#5F6368] hover:text-[#1F1F1F]'
            }`}
          >
            <PieChartIcon className="w-3.5 h-3.5" />
            <span>Tròn</span>
          </button>
        </div>
      </div>

      <div className="w-full h-[270px]">
        <ResponsiveContainer width="100%" height="100%">
          {chartType === 'bar' ? (
            <BarChart data={chart.data} margin={{ top: 8, right: 16, left: 4, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EAED" />
              <XAxis
                dataKey={chart.x_key}
                tick={{ fontSize: 11, fill: '#444746' }}
                interval={0}
                angle={chart.data.length > 5 ? -20 : 0}
                textAnchor={chart.data.length > 5 ? 'end' : 'middle'}
                height={chart.data.length > 5 ? 52 : 30}
              />
              <YAxis
                tickFormatter={formatCompactAxis}
                tick={{ fontSize: 11, fill: '#5F6368' }}
                width={56}
              />
              <Tooltip
                formatter={(value, name) => [
                  formatTooltipMoney(value, chart.unit),
                  String(name ?? primarySeries.label),
                ]}
                contentStyle={{
                  borderRadius: 12,
                  border: '1px solid #E1E3E1',
                  fontSize: 12,
                }}
              />
              {isMultiSeries && <Legend wrapperStyle={{ fontSize: 12 }} />}
              {isMultiSeries ? (
                seriesList.map((s, sIdx) => (
                  <Bar
                    key={s.key}
                    dataKey={s.key}
                    name={s.label}
                    fill={s.color || PIE_COLORS[sIdx % PIE_COLORS.length]}
                    radius={[6, 6, 0, 0]}
                    maxBarSize={36}
                  />
                ))
              ) : (
                <Bar
                  dataKey={primarySeries.key}
                  name={primarySeries.label}
                  fill={primarySeries.color}
                  radius={[6, 6, 0, 0]}
                  maxBarSize={48}
                >
                  {chart.data.map((_, idx) => (
                    <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                  ))}
                </Bar>
              )}
            </BarChart>
          ) : chartType === 'line' ? (
            <LineChart data={chart.data} margin={{ top: 8, right: 16, left: 4, bottom: 12 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E8EAED" />
              <XAxis
                dataKey={chart.x_key}
                tick={{ fontSize: 11, fill: '#444746' }}
              />
              <YAxis
                tickFormatter={formatCompactAxis}
                tick={{ fontSize: 11, fill: '#5F6368' }}
                width={56}
              />
              <Tooltip
                formatter={(value, name) => [
                  formatTooltipMoney(value, chart.unit),
                  String(name ?? primarySeries.label),
                ]}
                contentStyle={{
                  borderRadius: 12,
                  border: '1px solid #E1E3E1',
                  fontSize: 12,
                }}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {seriesList.map((s, sIdx) => (
                <Line
                  key={s.key}
                  type="monotone"
                  dataKey={s.key}
                  name={s.label}
                  stroke={s.color || PIE_COLORS[sIdx % PIE_COLORS.length]}
                  strokeWidth={2.5}
                  dot={{ r: 4, fill: s.color || PIE_COLORS[sIdx % PIE_COLORS.length] }}
                  activeDot={{ r: 6 }}
                />
              ))}
            </LineChart>
          ) : (
            <PieChart>
              <Pie
                data={chart.data}
                dataKey={primarySeries.key}
                nameKey={chart.x_key}
                cx="50%"
                cy="50%"
                innerRadius={48}
                outerRadius={88}
                paddingAngle={2}
                label={({ name, percent }) =>
                  `${String(name).slice(0, 14)}${String(name).length > 14 ? '…' : ''} (${Math.round(
                    (percent || 0) * 100
                  )}%)`
                }
                labelLine={{ stroke: '#9AA0A6' }}
              >
                {chart.data.map((_, idx) => (
                  <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                ))}
              </Pie>
              <Tooltip
                formatter={(value, name) => [
                  formatTooltipMoney(value, chart.unit),
                  String(name ?? primarySeries.label),
                ]}
                contentStyle={{
                  borderRadius: 12,
                  border: '1px solid #E1E3E1',
                  fontSize: 12,
                }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
            </PieChart>
          )}
        </ResponsiveContainer>
      </div>
    </div>
  );
}

interface RevenueChartPanelProps {
  analytics: AnalyticsPayload;
  query?: string;
  narrative?: string;
  sessionId?: string;
  isStreaming?: boolean;
  department?: string;
  preparedBy?: string;
}

export const RevenueChartPanel: React.FC<RevenueChartPanelProps> = ({
  analytics,
  query,
  narrative,
  sessionId,
  isStreaming = false,
  department,
  preparedBy,
}) => {
  const [exporting, setExporting] = useState(false);
  const [exportFeedback, setExportFeedback] = useState<{
    type: 'ok' | 'err';
    text: string;
  } | null>(null);

  const handleExportExcel = async () => {
    if (exporting || isStreaming) return;
    setExporting(true);
    setExportFeedback(null);
    try {
      const res = await exportAnalyticsExcel({
        analytics,
        query,
        narrative,
        session_id: sessionId,
        dataset_id: analytics.dataset_id,
        include_raw_data: true,
        report_title: 'BÁO CÁO PHÂN TÍCH DỮ LIỆU NỘI BỘ',
        department: department || undefined,
        prepared_by: preparedBy || undefined,
      });
      if (res.ok) {
        setExportFeedback({
          type: 'ok',
          text: `Đã tải ${res.fileName || 'báo cáo .xlsx'}`,
        });
        window.setTimeout(() => setExportFeedback(null), 3500);
      } else {
        setExportFeedback({
          type: 'err',
          text: res.error || 'Không thể xuất tệp báo cáo Excel.',
        });
      }
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="mb-4 space-y-3">
      {/* Header nguồn dữ liệu & nút xuất báo cáo Excel */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[#F0F4F9] px-3.5 py-2 text-xs text-[#444746]">
        <div className="flex flex-wrap items-center gap-2 font-medium text-[#0B57D0]">
          <FileSpreadsheet className="w-4 h-4 shrink-0" />
          <span>{analytics.file_name}</span>
          {analytics.sheet_name && (
            <span className="rounded-full bg-white px-2 py-0.5 text-[11px] text-[#444746] border border-[#D3E3FD]">
              Sheet: {analytics.sheet_name}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] text-[#5F6368]">
            {analytics.row_count.toLocaleString('vi-VN')} dòng phân tích
            {analytics.evaluated_formula_cells && analytics.evaluated_formula_cells > 0
              ? ` • Đã tính ${analytics.evaluated_formula_cells} ô công thức`
              : ''}
            {analytics.excluded_summary_rows && analytics.excluded_summary_rows > 0
              ? ` • Đã lọc ${analytics.excluded_summary_rows} dòng tổng`
              : ''}
          </span>
          <button
            type="button"
            onClick={() => void handleExportExcel()}
            disabled={exporting || isStreaming}
            title="Xuất báo cáo chuẩn Excel (.xlsx) gồm KPI, bảng tổng hợp, biểu đồ và dữ liệu làm sạch"
            className="inline-flex items-center gap-1.5 rounded-full bg-white border border-[#D3E3FD] px-3 py-1 text-[11px] font-semibold text-[#0B57D0] hover:bg-[#E8F0FE] disabled:opacity-50 disabled:cursor-not-allowed transition-colors shadow-sm"
          >
            {exporting ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                <span>Đang xuất...</span>
              </>
            ) : exportFeedback?.type === 'ok' ? (
              <>
                <Check className="w-3.5 h-3.5 text-[#137333]" />
                <span className="text-[#137333]">Đã xuất .xlsx</span>
              </>
            ) : (
              <>
                <Download className="w-3.5 h-3.5" />
                <span>Xuất Excel (.xlsx)</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Phản hồi lỗi khi xuất Excel */}
      {exportFeedback?.type === 'err' && (
        <div className="rounded-xl border border-red-200 bg-red-50 px-3.5 py-2 text-xs text-red-700">
          ⚠️ {exportFeedback.text}
        </div>
      )}

      {/* Hàng KPI Cards */}
      {analytics.kpis && analytics.kpis.length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          {analytics.kpis.map((kpi, idx) => (
            <div
              key={idx}
              className="rounded-2xl border border-[#E1E3E1] bg-[#F8FAFD] px-3.5 py-3 flex flex-col justify-between"
            >
              <span className="text-[11px] font-medium text-[#5F6368] uppercase tracking-wide">
                {kpi.label}
              </span>
              <span
                className="mt-1 text-base font-semibold text-[#1F1F1F] truncate"
                title={kpi.formatted_value}
              >
                {kpi.formatted_value}
              </span>
              <div className="mt-1 flex items-center gap-1 text-[11px]">
                {kpi.delta && (
                  <span
                    className={`inline-flex items-center gap-0.5 font-medium ${
                      kpi.delta_positive === false ? 'text-[#C5221F]' : 'text-[#137333]'
                    }`}
                  >
                    {kpi.delta_positive === false ? (
                      <TrendingDown className="w-3 h-3" />
                    ) : (
                      <TrendingUp className="w-3 h-3" />
                    )}
                    {kpi.delta}
                  </span>
                )}
              </div>
              {kpi.subtext && (
                <span className="text-[11px] text-[#5F6368] truncate mt-0.5" title={kpi.subtext}>
                  {kpi.subtext}
                </span>
              )}
            </div>
          ))}
        </div>
      )}

      {/* Lưu ý & đính chính dữ liệu (đồng bộ với sheet Tong_Quan_KPI) */}
      {analytics.data_notes && analytics.data_notes.length > 0 && (
        <div className="rounded-xl border border-[#F9AB00]/50 bg-[#FEF7E0] px-3.5 py-2.5 text-xs text-[#7A4F01] space-y-1">
          <div className="flex items-center gap-1.5 font-semibold">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>Lưu ý & đính chính dữ liệu</span>
          </div>
          <ul className="list-disc list-inside space-y-0.5">
            {analytics.data_notes.map((note, idx) => (
              <li key={idx}>{note}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Danh sách biểu đồ trực quan */}
      {analytics.charts && analytics.charts.length > 0 && (
        <div className="space-y-3">
          {analytics.charts.map((chart) => (
            <ChartCard key={chart.id} chart={chart} />
          ))}
        </div>
      )}
    </div>
  );
};
