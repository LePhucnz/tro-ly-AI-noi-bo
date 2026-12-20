import React, { useState } from 'react';
import { Database, Eye, EyeOff, Loader2, Lock, MessageSquare, ShieldCheck } from 'lucide-react';

interface AuthViewProps {
  onLogin: (params: {
    username: string;
    password: string;
  }) => Promise<{ ok: true } | { ok: false; error: string }>;
  onRegister: (params: {
    username: string;
    password: string;
    full_name: string;
    email?: string;
    department?: string;
  }) => Promise<{ ok: true } | { ok: false; error: string }>;
}

export const AuthView: React.FC<AuthViewProps> = ({ onLogin, onRegister }) => {
  const [tab, setTab] = useState<'login' | 'register'>('login');
  const [busy, setBusy] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Login form
  const [loginUsername, setLoginUsername] = useState('');
  const [loginPassword, setLoginPassword] = useState('');

  // Register form
  const [fullName, setFullName] = useState('');
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [department, setDepartment] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');

  const switchTab = (next: 'login' | 'register') => {
    setTab(next);
    setErrorMsg(null);
  };

  const handleLoginSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    if (!loginUsername.trim() || !loginPassword) {
      setErrorMsg('Vui lòng nhập đầy đủ tên đăng nhập/email và mật khẩu.');
      return;
    }
    setBusy(true);
    try {
      const res = await onLogin({
        username: loginUsername.trim(),
        password: loginPassword,
      });
      if (!res.ok) setErrorMsg(res.error);
    } finally {
      setBusy(false);
    }
  };

  const handleRegisterSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);

    const cleanFullName = fullName.trim();
    const cleanUser = username.trim();
    const cleanEmail = email.trim();
    const cleanDept = department.trim();

    if (!cleanFullName) {
      setErrorMsg('Vui lòng nhập họ và tên.');
      return;
    }
    if (cleanUser.length < 3 || !/^[a-zA-Z0-9._-]+$/.test(cleanUser)) {
      setErrorMsg(
        'Tên đăng nhập tối thiểu 3 ký tự, chỉ gồm chữ không dấu, số và ký tự ".", "_", "-".'
      );
      return;
    }
    if (cleanEmail && (!cleanEmail.includes('@') || !cleanEmail.split('@')[1]?.includes('.'))) {
      setErrorMsg('Địa chỉ email không hợp lệ.');
      return;
    }
    if (password.length < 6) {
      setErrorMsg('Mật khẩu phải có ít nhất 6 ký tự.');
      return;
    }
    if (password !== confirmPassword) {
      setErrorMsg('Mật khẩu xác nhận không khớp.');
      return;
    }

    setBusy(true);
    try {
      const res = await onRegister({
        username: cleanUser,
        password,
        full_name: cleanFullName,
        email: cleanEmail || undefined,
        department: cleanDept || undefined,
      });
      if (!res.ok) setErrorMsg(res.error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#F8FAFD] flex items-center justify-center p-4">
      <div className="w-full max-w-[960px] grid grid-cols-1 lg:grid-cols-12 rounded-3xl border border-[#E1E3E1] bg-white shadow-xl overflow-hidden">
        {/* Left Brand Panel */}
        <div className="lg:col-span-5 bg-[#041E49] text-white p-8 flex flex-col justify-between gap-8">
          <div className="space-y-4">
            <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-[#4285F4] via-[#9B72CB] to-[#D96570] flex items-center justify-center text-xl font-bold shadow-lg">
              ✦
            </div>
            <div>
              <h1 className="text-2xl font-semibold tracking-tight leading-snug">
                Trợ lý AI Nội bộ
              </h1>
              <p className="text-sm text-[#A8C7FA] mt-1.5 leading-relaxed">
                Không gian làm việc cá nhân cho Hỏi - Đáp tri thức, Phân tích số liệu & Tuyển dụng.
              </p>
            </div>
          </div>

          <div className="space-y-3.5 text-sm text-white/90">
            <div className="flex items-start gap-3">
              <MessageSquare className="w-5 h-5 text-[#A8C7FA] shrink-0 mt-0.5" />
              <div>
                <div className="font-medium">Lịch sử chat riêng biệt</div>
                <div className="text-xs text-white/70 mt-0.5">
                  Tự động lưu bền vững mọi phiên hỏi đáp và biểu đồ phân tích của riêng bạn.
                </div>
              </div>
            </div>
            <div className="flex items-start gap-3">
              <Database className="w-5 h-5 text-[#A8C7FA] shrink-0 mt-0.5" />
              <div>
                <div className="font-medium">Cơ sở tri thức cá nhân hóa</div>
                <div className="text-xs text-white/70 mt-0.5">
                  Mỗi tài khoản sở hữu kho Vector DB tách biệt hoàn toàn, không lẫn tài liệu.
                </div>
              </div>
            </div>
            <div className="flex items-start gap-3">
              <ShieldCheck className="w-5 h-5 text-[#A8C7FA] shrink-0 mt-0.5" />
              <div>
                <div className="font-medium">Bảo mật xác thực JWT & PBKDF2</div>
                <div className="text-xs text-white/70 mt-0.5">
                  Mật khẩu được băm an toàn và thu hồi token ngay khi đăng xuất.
                </div>
              </div>
            </div>
          </div>

          <div className="text-[11px] text-white/55 flex items-center gap-1.5">
            <Lock className="w-3.5 h-3.5 shrink-0" />
            <span>Link mời phỏng vấn ứng viên (/join/...) vẫn hoạt động công khai.</span>
          </div>
        </div>

        {/* Right Form Panel */}
        <div className="lg:col-span-7 p-7 sm:p-9 flex flex-col justify-center">
          <div className="flex rounded-full bg-[#F0F4F9] p-1 mb-6">
            <button
              type="button"
              onClick={() => switchTab('login')}
              className={`flex-1 py-2 rounded-full text-sm font-semibold transition-colors ${
                tab === 'login'
                  ? 'bg-white text-[#0B57D0] shadow-sm'
                  : 'text-[#5F6368] hover:text-[#1F1F1F]'
              }`}
            >
              Đăng nhập
            </button>
            <button
              type="button"
              onClick={() => switchTab('register')}
              className={`flex-1 py-2 rounded-full text-sm font-semibold transition-colors ${
                tab === 'register'
                  ? 'bg-white text-[#0B57D0] shadow-sm'
                  : 'text-[#5F6368] hover:text-[#1F1F1F]'
              }`}
            >
              Đăng ký tài khoản
            </button>
          </div>

          {errorMsg && (
            <div className="mb-4 rounded-2xl border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700">
              ⚠️ {errorMsg}
            </div>
          )}

          {tab === 'login' ? (
            <form onSubmit={(e) => void handleLoginSubmit(e)} className="space-y-4">
              <div>
                <h2 className="text-xl font-semibold text-[#1F1F1F]">Chào mừng quay lại</h2>
                <p className="text-xs text-[#5F6368] mt-1">
                  Đăng nhập để truy cập lịch sử chat và kho tài liệu riêng của bạn.
                </p>
              </div>

              <div>
                <label className="block text-xs font-medium text-[#444746] mb-1.5">
                  Tên đăng nhập hoặc Email
                </label>
                <input
                  type="text"
                  autoComplete="username"
                  value={loginUsername}
                  onChange={(e) => setLoginUsername(e.target.value)}
                  placeholder="VD: nguyenvana hoặc an@company.com"
                  className="w-full rounded-xl border border-[#C4C7C5] px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-[#1A73E8] focus:border-transparent"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[#444746] mb-1.5">Mật khẩu</label>
                <div className="relative">
                  <input
                    type={showPassword ? 'text' : 'password'}
                    autoComplete="current-password"
                    value={loginPassword}
                    onChange={(e) => setLoginPassword(e.target.value)}
                    placeholder="Nhập mật khẩu"
                    className="w-full rounded-xl border border-[#C4C7C5] px-3.5 py-2.5 pr-10 text-sm focus:outline-none focus:ring-2 focus:ring-[#1A73E8] focus:border-transparent"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword((s) => !s)}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 text-[#5F6368] hover:text-[#1F1F1F]"
                    title={showPassword ? 'Ẩn mật khẩu' : 'Hiện mật khẩu'}
                  >
                    {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
              </div>

              <button
                type="submit"
                disabled={busy}
                className="w-full inline-flex items-center justify-center gap-2 rounded-full bg-[#0B57D0] hover:bg-[#0842A0] disabled:opacity-50 text-white py-2.5 text-sm font-semibold transition-colors"
              >
                {busy ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Đang đăng nhập...</span>
                  </>
                ) : (
                  <span>Đăng nhập</span>
                )}
              </button>
            </form>
          ) : (
            <form onSubmit={(e) => void handleRegisterSubmit(e)} className="space-y-3.5">
              <div>
                <h2 className="text-xl font-semibold text-[#1F1F1F]">Tạo tài khoản mới</h2>
                <p className="text-xs text-[#5F6368] mt-1">
                  Tài khoản mới được cấp sẵn không gian lưu trữ và cơ sở tri thức riêng.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-[#444746] mb-1">
                    Họ và tên <span className="text-red-500">*</span>
                  </label>
                  <input
                    type="text"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Nguyễn Văn An"
                    className="w-full rounded-xl border border-[#C4C7C5] px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-[#444746] mb-1">
                    Tên đăng nhập <span className="text-red-500">*</span>
                  </label>
                  <input
                    type="text"
                    autoComplete="username"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    placeholder="nguyenvana"
                    className="w-full rounded-xl border border-[#C4C7C5] px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-[#444746] mb-1">
                    Email (tùy chọn)
                  </label>
                  <input
                    type="email"
                    autoComplete="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="an@company.com"
                    className="w-full rounded-xl border border-[#C4C7C5] px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-[#444746] mb-1">
                    Phòng ban (tùy chọn)
                  </label>
                  <input
                    type="text"
                    value={department}
                    onChange={(e) => setDepartment(e.target.value)}
                    placeholder="VD: Kế toán, Nhân sự, IT"
                    className="w-full rounded-xl border border-[#C4C7C5] px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-[#444746] mb-1">
                    Mật khẩu <span className="text-red-500">*</span>
                  </label>
                  <input
                    type={showPassword ? 'text' : 'password'}
                    autoComplete="new-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="Tối thiểu 6 ký tự"
                    className="w-full rounded-xl border border-[#C4C7C5] px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-[#444746] mb-1">
                    Xác nhận mật khẩu <span className="text-red-500">*</span>
                  </label>
                  <input
                    type={showPassword ? 'text' : 'password'}
                    autoComplete="new-password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    placeholder="Nhập lại mật khẩu"
                    className="w-full rounded-xl border border-[#C4C7C5] px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-[#1A73E8]"
                  />
                </div>
              </div>

              <label className="inline-flex items-center gap-2 text-xs text-[#5F6368] cursor-pointer">
                <input
                  type="checkbox"
                  checked={showPassword}
                  onChange={(e) => setShowPassword(e.target.checked)}
                  className="rounded border-slate-300"
                />
                <span>Hiện mật khẩu</span>
              </label>

              <button
                type="submit"
                disabled={busy}
                className="w-full inline-flex items-center justify-center gap-2 rounded-full bg-[#0B57D0] hover:bg-[#0842A0] disabled:opacity-50 text-white py-2.5 text-sm font-semibold transition-colors"
              >
                {busy ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Đang tạo tài khoản...</span>
                  </>
                ) : (
                  <span>Đăng ký & Bắt đầu sử dụng</span>
                )}
              </button>
            </form>
          )}
        </div>
      </div>
    </div>
  );
};
