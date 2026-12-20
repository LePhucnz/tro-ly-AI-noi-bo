import { useCallback, useEffect, useState } from 'react';
import {
  clearStoredAuthToken,
  fetchCurrentUser,
  getStoredAuthToken,
  loginUser,
  logoutUser,
  registerUser,
  setUnauthorizedHandler,
} from '../services/api';
import type { AuthUser } from '../types/api';

export function useAuth() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [checkingAuth, setCheckingAuth] = useState<boolean>(() => Boolean(getStoredAuthToken()));

  useEffect(() => {
    setUnauthorizedHandler(() => {
      setUser(null);
    });
    return () => {
      setUnauthorizedHandler(null);
    };
  }, []);

  useEffect(() => {
    const token = getStoredAuthToken();
    if (!token) {
      setCheckingAuth(false);
      return;
    }
    let mounted = true;
    void fetchCurrentUser().then((me) => {
      if (!mounted) return;
      if (me) {
        setUser(me);
      } else {
        clearStoredAuthToken();
        setUser(null);
      }
      setCheckingAuth(false);
    });
    return () => {
      mounted = false;
    };
  }, []);

  const login = useCallback(async (params: { username: string; password: string }) => {
    const res = await loginUser(params);
    if (res.ok && res.data) {
      setUser(res.data.user);
      return { ok: true as const };
    }
    return { ok: false as const, error: res.error || 'Đăng nhập thất bại.' };
  }, []);

  const register = useCallback(
    async (params: {
      username: string;
      password: string;
      full_name: string;
      email?: string;
      department?: string;
    }) => {
      const res = await registerUser(params);
      if (res.ok && res.data) {
        setUser(res.data.user);
        return { ok: true as const };
      }
      return { ok: false as const, error: res.error || 'Đăng ký thất bại.' };
    },
    []
  );

  const logout = useCallback(async () => {
    await logoutUser();
    setUser(null);
  }, []);

  return {
    user,
    checkingAuth,
    login,
    register,
    logout,
  };
}
