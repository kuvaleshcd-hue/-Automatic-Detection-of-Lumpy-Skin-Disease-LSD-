import React, { useState } from "react";
import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
  useNavigate,
} from "react-router-dom";
import { LandingPage } from "@/components/ui/landing-page";
import { LoginPage } from "@/components/ui/sign-in-page";
import { SignUpPage } from "@/components/ui/sign-up-page";
import { DashboardPage } from "@/components/ui/dashboard-page";
import SignUp from "@/components/ui/sign-up-1";
import { SignInPage, Testimonial } from "@/components/ui/sign-in";

const SAMPLE_TESTIMONIALS: Testimonial[] = [
  {
    avatarSrc:
      "https://images.unsplash.com/photo-1546445317-29f4545e9d53?q=80&w=400&auto=format&fit=crop",
    name: "Dr. Ananya Rao",
    handle: "@ananyavet",
    text: "Instant Grad-CAM lesion localization and 100% offline TFLite triage transformed our field dairy inspections.",
  },
  {
    avatarSrc:
      "https://images.unsplash.com/photo-1500595046743-cd271d694d30?q=80&w=400&auto=format&fit=crop",
    name: "Raghavendra Gowda",
    handle: "@kmfdairy",
    text: "The cow-only verification and certified 1-page PDF reports make veterinary quarantine handoffs effortless.",
  },
  {
    avatarSrc:
      "https://images.unsplash.com/photo-1570042225831-d98fa7577f1e?q=80&w=400&auto=format&fit=crop",
    name: "Dr. Vikram Patel",
    handle: "@bovinecare",
    text: "GIS outbreak tracking and nearest 1962 hospital lookup help us contain Lumpy Skin Disease clusters rapidly.",
  },
];

export function SignInRoute() {
  const navigate = useNavigate();
  const [notice, setNotice] = useState<string | null>(null);

  const handleSignIn = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const formData = new FormData(event.currentTarget);
    const email = String(formData.get("email") ?? "").trim();
    const password = String(formData.get("password") ?? "");
    if (!email || !password) return;

    const rawName = email.split("@")[0] || "User";
    const displayName = rawName.charAt(0).toUpperCase() + rawName.slice(1);

    localStorage.setItem(
      "auth_user",
      JSON.stringify({
        email,
        name: displayName,
        token: `auth-session-${Date.now()}`,
      })
    );
    navigate("/dashboard");
  };

  const handleGoogleSignIn = () => {
    setNotice(
      "Google OAuth is not configured in standalone mode. Please sign in with your email and password above."
    );
  };

  const handleResetPassword = () => {
    setNotice(
      "Password recovery instructions can be requested from your veterinary portal administrator."
    );
  };

  const handleCreateAccount = () => {
    navigate("/signup");
  };

  return (
    <SignInPage
      title={
        <span className="font-light text-foreground tracking-tighter">
          Welcome back
        </span>
      }
      description="Sign in to access the LSD AI Clinical Suite & Bovine Surveillance Dashboard"
      heroImageSrc="https://images.unsplash.com/photo-1546445317-29f4545e9d53?q=80&w=1600&auto=format&fit=crop"
      testimonials={SAMPLE_TESTIMONIALS}
      notice={notice}
      onSignIn={handleSignIn}
      onGoogleSignIn={handleGoogleSignIn}
      onResetPassword={handleResetPassword}
      onCreateAccount={handleCreateAccount}
    />
  );
}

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
        <Route path="/login" element={<SignInRoute />} />
        <Route path="/signin" element={<SignInRoute />} />
        <Route path="/signup" element={<SignUpDemo defaultMode="signup" />} />
        <Route path="/classic-login" element={<LoginPage />} />
        <Route path="/classic-signup" element={<SignUpPage />} />
        <Route path="/dashboard" element={<DashboardPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
