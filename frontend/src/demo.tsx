import React from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { LandingPage } from "@/components/ui/landing-page";
import { LoginPage } from "@/components/ui/sign-in-page";
import { SignUpPage } from "@/components/ui/sign-up-page";
import { DashboardPage } from "@/components/ui/dashboard-page";
import SignUp from "@/components/ui/sign-up-1";

export function SignUpDemo({
  defaultMode = "signup",
}: {
  defaultMode?: "signin" | "signup";
}) {
  return (
    <div className="flex min-h-screen w-full items-center justify-center bg-background p-6">
      <SignUp defaultMode={defaultMode} />
    </div>
  );
}

export default function Demo() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/landing" element={<LandingPage />} />
        <Route path="/login" element={<SignUpDemo defaultMode="signin" />} />
        <Route path="/signup" element={<SignUpDemo defaultMode="signup" />} />
        <Route path="/classic-login" element={<LoginPage />} />
        <Route path="/classic-signup" element={<SignUpPage />} />
        <Route path="/dashboard" element={<DashboardPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
