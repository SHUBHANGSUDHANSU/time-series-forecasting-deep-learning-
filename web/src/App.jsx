import React, { useMemo, useState } from 'react'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  ResponsiveContainer
} from 'recharts'

const API_URL = (import.meta.env.VITE_API_URL || '/api').trim().replace(/\/$/, '')

const defaultForm = {
  dataset: 'walmart',
  csv_path: 'data/raw/walmart_sales.csv',
  store_id: 1,
  dept_id: 1,
  window_size: 12,
  future_weeks: 8,
  model: 'lstm',
  epochs: 20,
  learning_rate: 0.001,
  arima_p: 1,
  arima_d: 1,
  arima_q: 1,
  n_splits: 5,
  test_size: 8,
  step_size: 4,
  min_train_size: '',
  lb_top_k: 5,
  lb_bottom_k: 5,
  lb_max_stores: 0,
  lb_min_points: 80,
  lb_epochs: 5
}

function mergeSeries(history = [], forecast = []) {
  const map = new Map()
  history.forEach((row) => {
    map.set(row.date, { date: row.date, history: row.value })
  })
  forecast.forEach((row) => {
    const existing = map.get(row.date) || { date: row.date }
    map.set(row.date, { ...existing, forecast: row.value })
  })
  return Array.from(map.values())
}

function toNum(v) {
  return Number(v)
}

function inferDatasetSchema(dataset, csvPath) {
  if (dataset === 'walmart') return 'walmart'
  if (dataset === 'amazon') return 'amazon'
  const p = `${csvPath || ''}`.toLowerCase()
  if (p.includes('amazon')) return 'amazon'
  if (p.includes('walmart')) return 'walmart'
  return 'unknown'
}

export default function App() {
  const [mode, setMode] = useState('forecast') // forecast | backtest | leaderboard
  const [form, setForm] = useState(defaultForm)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [backtestResult, setBacktestResult] = useState(null)
  const [leaderboardResult, setLeaderboardResult] = useState(null)
  const [view, setView] = useState('chart')
  const [showHistory, setShowHistory] = useState(true)
  const [showLoss, setShowLoss] = useState(true)

  const isArima = form.model === 'arima'
  const datasetSchema = inferDatasetSchema(form.dataset, form.csv_path)
  const isWalmartDataset = datasetSchema === 'walmart'

  const onChange = (e) => {
    const { name, value } = e.target
    setForm((prev) => ({ ...prev, [name]: value }))
  }

  const onDatasetChange = (e) => {
    const dataset = e.target.value
    setForm((prev) => ({
      ...prev,
      dataset,
      csv_path:
        dataset === 'walmart'
          ? 'data/raw/walmart_sales.csv'
          : dataset === 'amazon'
            ? 'data/raw/Amazon.csv'
            : prev.csv_path
    }))
  }

  const resetForm = () => setForm(defaultForm)

  const chartData = useMemo(() => mergeSeries(result?.history, result?.forecast), [result])
  const backtestChartData = useMemo(
    () =>
      (backtestResult?.windows || []).map((w) => ({
        split: `S${w.split}`,
        mae: w.mae,
        rmse: w.rmse,
        wmape: w.wmape
      })),
    [backtestResult]
  )
  const leaderboardTopData = useMemo(
    () => (leaderboardResult?.top_stores || []).map((r) => ({ store: `S${r.store}`, wmape: r.wmape_mean })),
    [leaderboardResult]
  )
  const leaderboardBottomData = useMemo(
    () => (leaderboardResult?.bottom_stores || []).map((r) => ({ store: `S${r.store}`, wmape: r.wmape_mean })),
    [leaderboardResult]
  )

  const downloadForecast = () => {
    if (!result?.forecast) return
    const rows = ['Date,Forecasted_Sales', ...result.forecast.map((r) => `${r.date},${r.value}`)]
    const blob = new Blob([rows.join('\n')], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'forecast.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  const downloadBacktest = () => {
    if (!backtestResult?.windows?.length) return
    const header = 'split,train_end_date,test_start_date,test_end_date,n_train,n_test,mae,rmse,wmape'
    const lines = backtestResult.windows.map(
      (w) =>
        `${w.split},${w.train_end_date},${w.test_start_date},${w.test_end_date},${w.n_train},${w.n_test},${w.mae},${w.rmse},${w.wmape}`
    )
    const blob = new Blob([header, ...lines].join('\n'), { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'walk_forward_backtest.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  const downloadLeaderboard = () => {
    if (!leaderboardResult?.rows?.length) return
    const header = 'store,points,mae_mean,mae_std,rmse_mean,rmse_std,wmape_mean,wmape_std'
    const lines = leaderboardResult.rows.map(
      (r) =>
        `${r.store},${r.points},${r.mae_mean},${r.mae_std},${r.rmse_mean},${r.rmse_std},${r.wmape_mean},${r.wmape_std}`
    )
    const blob = new Blob([header, ...lines].join('\n'), { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'store_predictability_leaderboard.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  const runForecast = async () => {
    setLoading(true)
    setError('')
    setResult(null)

    const payload = {
      csv_path: form.csv_path,
      store_id: toNum(form.store_id),
      dept_id: toNum(form.dept_id),
      window_size: toNum(form.window_size),
      future_weeks: toNum(form.future_weeks),
      model: form.model,
      epochs: toNum(form.epochs),
      learning_rate: toNum(form.learning_rate),
      arima_p: toNum(form.arima_p),
      arima_d: toNum(form.arima_d),
      arima_q: toNum(form.arima_q)
    }

    try {
      const res = await fetch(`${API_URL}/forecast`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      })

      if (!res.ok) {
        const msg = await res.text()
        throw new Error(msg)
      }

      const data = await res.json()
      setResult(data)
    } catch (err) {
      const message = err?.message || 'Request failed'
      if (message.toLowerCase().includes('failed to fetch') || message.toLowerCase().includes('load failed')) {
        setError(`Cannot reach API at ${API_URL}. Check that the Render backend is live, then try again.`)
      } else {
        setError(message)
      }
    } finally {
      setLoading(false)
    }
  }

  const runBacktest = async () => {
    setLoading(true)
    setError('')
    setBacktestResult(null)

    const minTrain =
      `${form.min_train_size}`.trim() === '' ? null : toNum(form.min_train_size)

    const payload = {
      csv_path: form.csv_path,
      store_id: toNum(form.store_id),
      dept_id: toNum(form.dept_id),
      model: form.model,
      window_size: toNum(form.window_size),
      epochs: toNum(form.epochs),
      learning_rate: toNum(form.learning_rate),
      n_splits: toNum(form.n_splits),
      test_size: toNum(form.test_size),
      step_size: toNum(form.step_size),
      min_train_size: minTrain,
      arima_p: toNum(form.arima_p),
      arima_d: toNum(form.arima_d),
      arima_q: toNum(form.arima_q)
    }

    try {
      const res = await fetch(`${API_URL}/backtest`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      })

      if (!res.ok) {
        const msg = await res.text()
        throw new Error(msg)
      }

      const data = await res.json()
      setBacktestResult(data)
    } catch (err) {
      const message = err?.message || 'Request failed'
      if (message.toLowerCase().includes('failed to fetch') || message.toLowerCase().includes('load failed')) {
        setError(`Cannot reach API at ${API_URL}. Check that the Render backend is live, then try again.`)
      } else {
        setError(message)
      }
    } finally {
      setLoading(false)
    }
  }

  const runLeaderboard = async () => {
    if (!isWalmartDataset) {
      setError('Leaderboard requires Walmart schema (Store, Dept, Date, Weekly_Sales).')
      return
    }
    setLoading(true)
    setError('')
    setLeaderboardResult(null)

    const minTrain = `${form.min_train_size}`.trim() === '' ? null : toNum(form.min_train_size)
    const maxStores = toNum(form.lb_max_stores) <= 0 ? null : toNum(form.lb_max_stores)

    const payload = {
      csv_path: form.csv_path,
      model: form.model,
      window_size: toNum(form.window_size),
      epochs: toNum(form.lb_epochs),
      learning_rate: toNum(form.learning_rate),
      n_splits: toNum(form.n_splits),
      test_size: toNum(form.test_size),
      step_size: toNum(form.step_size),
      min_train_size: minTrain,
      min_points: toNum(form.lb_min_points),
      top_k: toNum(form.lb_top_k),
      bottom_k: toNum(form.lb_bottom_k),
      max_stores: maxStores,
      arima_p: toNum(form.arima_p),
      arima_d: toNum(form.arima_d),
      arima_q: toNum(form.arima_q)
    }

    try {
      const res = await fetch(`${API_URL}/leaderboard`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      })
      if (!res.ok) {
        const msg = await res.text()
        throw new Error(msg)
      }
      const data = await res.json()
      setLeaderboardResult(data)
    } catch (err) {
      const message = err?.message || 'Request failed'
      if (message.toLowerCase().includes('failed to fetch') || message.toLowerCase().includes('load failed')) {
        setError(`Cannot reach API at ${API_URL}. Check that the Render backend is live, then try again.`)
      } else {
        setError(message)
      }
    } finally {
      setLoading(false)
    }
  }

  const submit = async (e) => {
    e.preventDefault()
    if (mode === 'backtest') {
      await runBacktest()
    } else if (mode === 'leaderboard') {
      await runLeaderboard()
    } else {
      await runForecast()
    }
  }

  return (
    <div className="page">
      <div className="bg-orb orb-1" />
      <div className="bg-orb orb-2" />
      <div className="bg-orb orb-3" />

      <header className="topbar">
        <div className="brand">
          <span className="logo-dot" />
          <div>
            <div className="brand-title">Time Series Forecasting Using Deep Learning</div>
            <div className="brand-sub">Forecast Studio</div>
          </div>
        </div>
        <nav className="nav">
          <a href="#inputs">Platform</a>
          <a href="#results">Analytics</a>
          <a href="#why-us">Why Us</a>
          <a href="#resources">Resources</a>
        </nav>
        <div className="topbar-actions">
          <span className={`status ${loading ? 'live' : ''}`}>{loading ? 'Running' : 'Ready'}</span>
          <button className="ghost" type="button" onClick={resetForm}>Reset</button>
          <button
            type="button"
            onClick={() => (mode === 'backtest' ? runBacktest() : mode === 'leaderboard' ? runLeaderboard() : runForecast())}
            disabled={loading}
          >
            {mode === 'backtest' ? 'Run Backtest' : mode === 'leaderboard' ? 'Run Leaderboard' : 'Run Forecast'}
          </button>
        </div>
      </header>

      <section className="hero">
        <div className="hero-copy">
          <div className="pill">Time Series Forecasting Using Deep Learning</div>
          <h1>Forecast and validate with walk-forward backtesting.</h1>
          <p>
            Use Forecast mode for predictions and Backtesting mode for rolling-window robustness:
            mean/std of MAE, RMSE, and WMAPE.
          </p>
          <div className="hero-actions">
            <button type="button" onClick={() => setMode('forecast')} className={mode === 'forecast' ? '' : 'ghost'}>
              Forecast Tab
            </button>
            <button type="button" onClick={() => setMode('backtest')} className={mode === 'backtest' ? '' : 'ghost'}>
              Backtesting Tab
            </button>
            <button type="button" onClick={() => setMode('leaderboard')} className={mode === 'leaderboard' ? '' : 'ghost'}>
              Leaderboard Tab
            </button>
          </div>
        </div>
        <div className="hero-card">
          <div className="metric">
            <span>Mode</span>
            <strong>{mode === 'backtest' ? 'BACKTEST' : mode === 'leaderboard' ? 'LEADERBOARD' : 'FORECAST'}</strong>
          </div>
          <div className="metric">
            <span>Model</span>
            <strong>{form.model.toUpperCase()}</strong>
          </div>
          <div className="metric">
            <span>Store / Dept</span>
            <strong>{form.store_id} / {form.dept_id}</strong>
          </div>
        </div>
      </section>

      <div className="layout">
        <form id="inputs" className="card" onSubmit={submit}>
          <div className="card-header">
            <h2>{mode === 'backtest' ? 'Backtesting Inputs' : mode === 'leaderboard' ? 'Leaderboard Inputs' : 'Forecast Inputs'}</h2>
            <div className="actions">
              <button type="button" className={mode === 'forecast' ? '' : 'ghost'} onClick={() => setMode('forecast')}>
                Forecast
              </button>
              <button type="button" className={mode === 'backtest' ? '' : 'ghost'} onClick={() => setMode('backtest')}>
                Backtesting
              </button>
              <button type="button" className={mode === 'leaderboard' ? '' : 'ghost'} onClick={() => setMode('leaderboard')}>
                Leaderboard
              </button>
            </div>
          </div>

          <label>
            Dataset
            <select name="dataset" value={form.dataset} onChange={onDatasetChange}>
              <option value="walmart">Walmart</option>
              <option value="amazon">Amazon</option>
              <option value="custom">Custom</option>
            </select>
          </label>

          <label>
            CSV Path
            <input name="csv_path" value={form.csv_path} onChange={onChange} />
          </label>

          {mode !== 'leaderboard' && isWalmartDataset && (
            <div className="row">
              <label>
                Store ID
                <input name="store_id" type="number" value={form.store_id} onChange={onChange} />
              </label>
              <label>
                Dept ID
                <input name="dept_id" type="number" value={form.dept_id} onChange={onChange} />
              </label>
            </div>
          )}
          {mode !== 'leaderboard' && !isWalmartDataset && (
            <p className="muted">Store/Dept filtering is disabled for this dataset schema.</p>
          )}

          <label>
            Model
            <select name="model" value={form.model} onChange={onChange}>
              <option value="lstm">LSTM</option>
              <option value="gru">GRU</option>
              <option value="arima">ARIMA</option>
            </select>
          </label>

          {!isArima && (
            <label>
              Window Size (weeks)
              <input name="window_size" type="number" value={form.window_size} onChange={onChange} />
            </label>
          )}

          <details className="advanced" open>
            <summary>
              {mode === 'backtest'
                ? 'Backtest settings'
                : mode === 'leaderboard'
                  ? 'Leaderboard settings'
                  : 'Forecast settings'}
            </summary>

            {mode === 'forecast' && (
              <label>
                Forecast Horizon (weeks)
                <input name="future_weeks" type="number" value={form.future_weeks} onChange={onChange} />
              </label>
            )}

            {mode === 'backtest' && (
              <div className="row row-2">
                <label>
                  Backtest windows
                  <input name="n_splits" type="number" min="2" value={form.n_splits} onChange={onChange} />
                </label>
                <label>
                  Test size per window
                  <input name="test_size" type="number" min="2" value={form.test_size} onChange={onChange} />
                </label>
                <label>
                  Step size
                  <input name="step_size" type="number" min="1" value={form.step_size} onChange={onChange} />
                </label>
                <label>
                  Min train size (optional)
                  <input name="min_train_size" type="number" min="1" value={form.min_train_size} onChange={onChange} />
                </label>
              </div>
            )}

            {mode === 'leaderboard' && (
              <div className="row row-2">
                <label>
                  Top stores
                  <input name="lb_top_k" type="number" min="1" value={form.lb_top_k} onChange={onChange} />
                </label>
                <label>
                  Bottom stores
                  <input name="lb_bottom_k" type="number" min="1" value={form.lb_bottom_k} onChange={onChange} />
                </label>
                <label>
                  Max stores (0 = all)
                  <input name="lb_max_stores" type="number" min="0" value={form.lb_max_stores} onChange={onChange} />
                </label>
                <label>
                  Min points/store
                  <input name="lb_min_points" type="number" min="20" value={form.lb_min_points} onChange={onChange} />
                </label>
              </div>
            )}

            {!isArima && (
              <>
                <label>
                  {mode === 'leaderboard' ? 'Leaderboard Epochs' : 'Training Epochs'}
                  <input
                    name={mode === 'leaderboard' ? 'lb_epochs' : 'epochs'}
                    type="number"
                    min="1"
                    max="10000"
                    step="1"
                    value={mode === 'leaderboard' ? form.lb_epochs : form.epochs}
                    onChange={onChange}
                  />
                </label>
                <label>
                  Learning Rate
                  <input
                    name="learning_rate"
                    type="number"
                    step="0.0001"
                    value={form.learning_rate}
                    onChange={onChange}
                  />
                </label>
              </>
            )}

            {isArima && (
              <div className="row">
                <label>
                  ARIMA p
                  <input name="arima_p" type="number" value={form.arima_p} onChange={onChange} />
                </label>
                <label>
                  ARIMA d
                  <input name="arima_d" type="number" value={form.arima_d} onChange={onChange} />
                </label>
                <label>
                  ARIMA q
                  <input name="arima_q" type="number" value={form.arima_q} onChange={onChange} />
                </label>
              </div>
            )}
          </details>

          <button type="submit" disabled={loading}>
            {loading ? 'Running...' : mode === 'backtest' ? 'Run Backtest' : mode === 'leaderboard' ? 'Run Leaderboard' : 'Run Forecast'}
          </button>
          {mode === 'leaderboard' && !isWalmartDataset && (
            <p className="muted">Leaderboard works only with Walmart-format data.</p>
          )}

          {error && <div className="error">{error}</div>}
        </form>

        <div id="results" className="card">
          <div className="card-header">
            <h2>{mode === 'backtest' ? 'Backtesting Results' : mode === 'leaderboard' ? 'Leaderboard Results' : 'Forecast Results'}</h2>
            <div className="actions">
              {mode === 'forecast' && result && (
                <button type="button" className="ghost" onClick={downloadForecast}>Download CSV</button>
              )}
              {mode === 'backtest' && backtestResult && (
                <button type="button" className="ghost" onClick={downloadBacktest}>Download CSV</button>
              )}
              {mode === 'leaderboard' && leaderboardResult && (
                <button type="button" className="ghost" onClick={downloadLeaderboard}>Download CSV</button>
              )}
              <button type="button" className="ghost" onClick={() => setView('chart')}>Chart</button>
              <button type="button" className="ghost" onClick={() => setView('table')}>Table</button>
            </div>
          </div>

          {mode === 'forecast' && !result && <p className="muted">Run forecast to see metrics and charts.</p>}
          {mode === 'backtest' && !backtestResult && <p className="muted">Run backtest to see rolling-window metrics.</p>}
          {mode === 'leaderboard' && !leaderboardResult && <p className="muted">Run leaderboard to rank top/bottom predictable stores.</p>}

          {mode === 'forecast' && result && (
            <>
              <div className="metrics">
                <div>
                  <div className="metric-label">RMSE</div>
                  <div className="metric-value">{result.rmse.toFixed(2)}</div>
                </div>
                <div>
                  <div className="metric-label">MAE</div>
                  <div className="metric-value">{result.mae.toFixed(2)}</div>
                </div>
                <div>
                  <div className="metric-label">Forecast Weeks</div>
                  <div className="metric-value">{form.future_weeks}</div>
                </div>
              </div>

              <p className="muted">
                Interpretation: On average, predictions deviate by ±{result.mae.toFixed(2)} weekly sales.
                That is about {result.mae_pct.toFixed(2)}% of average weekly sales (avg = {result.avg_sales.toFixed(2)}).
              </p>
              {!isWalmartDataset && (
                <p className="muted">
                  Note: this run uses {datasetSchema.toUpperCase()}-style schema (store/dept filters not applied).
                </p>
              )}

              {view === 'chart' && (
                <>
                  <div className="toggles">
                    <label>
                      <input type="checkbox" checked={showHistory} onChange={() => setShowHistory(!showHistory)} />
                      Show history
                    </label>
                    <label>
                      <input type="checkbox" checked={showLoss} onChange={() => setShowLoss(!showLoss)} />
                      Show {result.model === 'arima' ? 'error' : 'loss'} curve
                    </label>
                  </div>

                  <h3>Sales Trend + Forecast</h3>
                  <div className="chart">
                    <ResponsiveContainer width="100%" height={320}>
                      <LineChart data={chartData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="date" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        {showHistory && (
                          <Line type="monotone" dataKey="history" name="Historical" stroke="#fca311" strokeWidth={2} dot={false} />
                        )}
                        <Line type="monotone" dataKey="forecast" name="Forecast" stroke="#8ecae6" strokeWidth={2} dot />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>

                  {showLoss && (
                    <>
                      <h3>{result.model === 'arima' ? 'Error Curve' : 'Loss Curve'}</h3>
                      <div className="chart">
                        <ResponsiveContainer width="100%" height={240}>
                          <LineChart data={result.model === 'arima' ? result.error_curve : result.loss_curve}>
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis dataKey={result.model === 'arima' ? 'date' : 'epoch'} />
                            <YAxis />
                            <Tooltip />
                            <Legend />
                            <Line
                              type="monotone"
                              dataKey="value"
                              name={result.model === 'arima' ? 'Absolute Error' : 'Training Loss'}
                              stroke="#e85d04"
                              strokeWidth={2}
                              dot={false}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </>
                  )}

                </>
              )}

              {view === 'table' && (
                <div className="table">
                  <table>
                    <thead>
                      <tr>
                        <th>Date</th>
                        <th>Forecasted Sales</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.forecast.map((row) => (
                        <tr key={row.date}>
                          <td>{row.date}</td>
                          <td>{row.value.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}

          {mode === 'backtest' && backtestResult && (
            <>
              <div className="metrics">
                <div>
                  <div className="metric-label">MAE (mean ± std)</div>
                  <div className="metric-value">
                    {backtestResult.summary.mae_mean.toFixed(2)} ± {backtestResult.summary.mae_std.toFixed(2)}
                  </div>
                </div>
                <div>
                  <div className="metric-label">RMSE (mean ± std)</div>
                  <div className="metric-value">
                    {backtestResult.summary.rmse_mean.toFixed(2)} ± {backtestResult.summary.rmse_std.toFixed(2)}
                  </div>
                </div>
                <div>
                  <div className="metric-label">WMAPE (mean ± std)</div>
                  <div className="metric-value">
                    {backtestResult.summary.wmape_mean.toFixed(2)}% ± {backtestResult.summary.wmape_std.toFixed(2)}%
                  </div>
                </div>
              </div>

              <p className="muted">
                Walk-forward robustness on {backtestResult.summary.n_splits} rolling windows, each with
                test size {backtestResult.summary.test_size} weeks and step size {backtestResult.summary.step_size} weeks.
              </p>

              {view === 'chart' && (
                <>
                  <h3>Per-window MAE/RMSE</h3>
                  <div className="chart">
                    <ResponsiveContainer width="100%" height={280}>
                      <LineChart data={backtestChartData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="split" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="mae" name="MAE" stroke="#8ecae6" strokeWidth={2} />
                        <Line type="monotone" dataKey="rmse" name="RMSE" stroke="#fca311" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>

                  <h3>Per-window WMAPE (%)</h3>
                  <div className="chart">
                    <ResponsiveContainer width="100%" height={220}>
                      <LineChart data={backtestChartData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="split" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="wmape" name="WMAPE (%)" stroke="#e85d04" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </>
              )}

              {view === 'table' && (
                <div className="table">
                  <table>
                    <thead>
                      <tr>
                        <th>Split</th>
                        <th>Train End</th>
                        <th>Test Start</th>
                        <th>Test End</th>
                        <th>MAE</th>
                        <th>RMSE</th>
                        <th>WMAPE (%)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {backtestResult.windows.map((row) => (
                        <tr key={row.split}>
                          <td>{row.split}</td>
                          <td>{row.train_end_date}</td>
                          <td>{row.test_start_date}</td>
                          <td>{row.test_end_date}</td>
                          <td>{row.mae.toFixed(2)}</td>
                          <td>{row.rmse.toFixed(2)}</td>
                          <td>{row.wmape.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}

          {mode === 'leaderboard' && leaderboardResult && (
            <>
              <div className="metrics">
                <div>
                  <div className="metric-label">Stores Evaluated</div>
                  <div className="metric-value">{leaderboardResult.meta.stores_evaluated}</div>
                </div>
                <div>
                  <div className="metric-label">Best WMAPE</div>
                  <div className="metric-value">
                    {leaderboardResult.top_stores?.length ? `${leaderboardResult.top_stores[0].wmape_mean.toFixed(2)}%` : '-'}
                  </div>
                </div>
                <div>
                  <div className="metric-label">Worst WMAPE</div>
                  <div className="metric-value">
                    {leaderboardResult.bottom_stores?.length ? `${leaderboardResult.bottom_stores[0].wmape_mean.toFixed(2)}%` : '-'}
                  </div>
                </div>
              </div>

              <p className="muted">
                Leaderboard ranks stores by predictability using walk-forward WMAPE
                (lower is better), model: {leaderboardResult.meta.model.toUpperCase()}.
              </p>

              {view === 'chart' && (
                <>
                  <h3>Top Predictable Stores (lower WMAPE)</h3>
                  <div className="chart">
                    <ResponsiveContainer width="100%" height={260}>
                      <LineChart data={leaderboardTopData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="store" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="wmape" name="WMAPE (%)" stroke="#2a9d8f" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>

                  <h3>Bottom Predictable Stores (higher WMAPE)</h3>
                  <div className="chart">
                    <ResponsiveContainer width="100%" height={260}>
                      <LineChart data={leaderboardBottomData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="store" />
                        <YAxis />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="wmape" name="WMAPE (%)" stroke="#e76f51" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </>
              )}

              {view === 'table' && (
                <div className="table">
                  <table>
                    <thead>
                      <tr>
                        <th>Store</th>
                        <th>Points</th>
                        <th>MAE Mean</th>
                        <th>RMSE Mean</th>
                        <th>WMAPE Mean (%)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {leaderboardResult.rows.map((row) => (
                        <tr key={row.store}>
                          <td>{row.store}</td>
                          <td>{row.points}</td>
                          <td>{row.mae_mean.toFixed(2)}</td>
                          <td>{row.rmse_mean.toFixed(2)}</td>
                          <td>{row.wmape_mean.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      <section id="why-us" className="why">
        <div className="why-head">
          <h2>Why teams choose Forecast Studio</h2>
          <p>
            Built for fast decision loops: clear metrics, interpretable curves, walk-forward validation,
            and exportable outputs for planning workflows.
          </p>
        </div>
        <div className="why-grid">
          <div className="why-card">
            <h3>Model comparison in one view</h3>
            <p>Switch between LSTM, GRU, and ARIMA without changing your workflow.</p>
          </div>
          <div className="why-card">
            <h3>Walk-forward robustness</h3>
            <p>Validate on rolling windows instead of one split and report mean/std metrics.</p>
          </div>
          <div className="why-card">
            <h3>Business-ready interpretation</h3>
            <p>MAE is translated into percentage impact for executive-friendly summaries.</p>
          </div>
          <div className="why-card">
            <h3>Forecasts you can ship</h3>
            <p>Export forecast and backtest tables instantly for reporting or dashboards.</p>
          </div>
        </div>
      </section>

      <section id="resources" className="resources">
        <div className="resources-head">
          <h2>Resources</h2>
          <p>Everything needed to run, evaluate, and present this project.</p>
        </div>
        <div className="resources-grid">
          <div className="resource-card">
            <h3>Dataset Files</h3>
            <p>`data/raw/walmart_sales.csv`</p>
            <p>`data/raw/Amazon.csv`</p>
            <p>`data/raw/features.csv`</p>
            <p>`data/raw/stores.csv`</p>
          </div>
          <div className="resource-card">
            <h3>Run Commands</h3>
            <p>`python api.py`</p>
            <p>`streamlit run app.py`</p>
            <p>`npm run dev` (inside `web/`)</p>
          </div>
          <div className="resource-card">
            <h3>API Endpoints</h3>
            <p>`GET /health`</p>
            <p>`POST /forecast`</p>
            <p>`POST /backtest`</p>
            <p>`POST /leaderboard`</p>
          </div>
          <div className="resource-card">
            <h3>Output Artifacts</h3>
            <p>`results/plots/` (charts)</p>
            <p>`results/metrics.txt`</p>
            <p>`results/backtesting/` (window metrics)</p>
          </div>
        </div>
      </section>
    </div>
  )
}
