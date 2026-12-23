"use client";

import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { EyeIcon, EyeOffIcon } from "lucide-react";

import { Avatar, AvatarFallback, AvatarImage } from "@/components/ui/avatar";
import { Button } from "@/components/ui/button";
import { Field, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupInput,
} from "@/components/ui/input-group";
import { FancyButton } from "@/components/ui/sign-up-1-utils/fancy-button";
import { Icons } from "@/components/ui/sign-up-1-utils/icons";

const socials = [
  { icon: Icons.Google, name: "google", label: "Google" },
  { icon: Icons.Apple, name: "apple", label: "Apple" },
  { icon: Icons.GitHub, name: "github", label: "GitHub" },
] as const;

export interface SignUpProps {
  defaultMode?: "signin" | "signup";
}

export function SignUp({ defaultMode = "signup" }: SignUpProps) {
  const navigate = useNavigate();
  const [mode, setMode] = useState<"signin" | "signup">(defaultMode);
  const [showPassword, setShowPassword] = useState(false);
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    setMode(defaultMode);
    setNotice(null);
  }, [defaultMode]);

  const isSignIn = mode === "signin";

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmedEmail = email.trim();
    if (!trimmedEmail || !password) return;

    const fallbackName = trimmedEmail.split("@")[0] || "User";
    const derivedName =
      fullName.trim() ||
      fallbackName.charAt(0).toUpperCase() + fallbackName.slice(1);

    localStorage.setItem(
      "auth_user",
      JSON.stringify({
        email: trimmedEmail,
        name: derivedName,
        token: `auth-session-${Date.now()}`,
      })
    );
    navigate("/dashboard");
  };

  const handleSocialClick = (providerLabel: string) => {
    setNotice(
      `${providerLabel} OAuth is not configured in standalone mode. Sign in with your email and password below.`
    );
  };

  const handleModeToggle = () => {
    const nextMode = isSignIn ? "signup" : "signin";
    setMode(nextMode);
    setNotice(null);
    navigate(nextMode === "signin" ? "/login" : "/signup");
  };

  return (
    <main className="w-full max-w-xl rounded-4xl lg:max-w-4xl lg:bg-muted lg:p-1">
      <section className="grid grid-cols-1 lg:grid-cols-2">
        <div className="flex flex-col gap-6 rounded-3xl bg-card p-6 shadow-elevated-lg">
          <div className="flex flex-col items-center gap-4">
            <FancyButton
              type="button"
              size="icon-lg"
              className="size-14 rounded-xl"
              aria-label="Home"
              onClick={() => navigate("/")}
            >
              <Icons.Logo className="size-9" />
            </FancyButton>
            <div className="text-center">
              <h1 className="text-xl font-semibold text-foreground">
                {isSignIn ? "Welcome back" : "Create your account"}
              </h1>
              <p className="text-md text-muted-foreground">
                {isSignIn
                  ? "Sign in to access the LSD AI Clinical Suite."
                  : "Get started in just a few steps."}
              </p>
            </div>
          </div>

          <div className="flex gap-3 *:h-10 *:flex-1 [&>button>svg]:size-5">
            {socials.map(({ icon: Icon, name, label }) => (
              <Button
                key={name}
                type="button"
                variant="secondary"
                aria-label={`Continue with ${label}`}
                onClick={() => handleSocialClick(label)}
              >
                <Icon />
              </Button>
            ))}
          </div>

          {notice && (
            <p className="rounded-lg border border-border bg-muted/60 px-3 py-2 text-center text-xs text-muted-foreground">
              {notice}
            </p>
          )}

          <div className="relative text-center text-xs uppercase text-muted-foreground before:absolute before:inset-x-0 before:top-1/2 before:h-px before:bg-border/50 before:content-['']">
            <span className="relative bg-card px-2">or with</span>
          </div>

          <form onSubmit={handleSubmit} className="flex flex-col gap-3">
            {!isSignIn && (
              <Field className="gap-1">
                <FieldLabel htmlFor="name" className="gap-0">
                  Full Name <span className="text-primary">*</span>
                </FieldLabel>
                <Input
                  id="name"
                  type="text"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Dr. Kuvalesh CD"
                  className="h-10"
                  required
                />
              </Field>
            )}

            <Field className="gap-1">
              <FieldLabel htmlFor="email" className="gap-0">
                Email <span className="text-primary">*</span>
              </FieldLabel>
              <Input
                id="email"
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="veterinarian@livestock.com"
                className="h-10"
                required
              />
            </Field>

            <Field className="gap-1">
              <FieldLabel htmlFor="password" className="gap-0">
                Password <span className="text-primary">*</span>
              </FieldLabel>
              <InputGroup className="h-10">
                <InputGroupInput
                  id="password"
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••••"
                  className="h-10"
                  required
                />
                <InputGroupAddon align="inline-end">
                  <InputGroupButton
                    size="icon-xs"
                    type="button"
                    onClick={() => setShowPassword(!showPassword)}
                    aria-label={
                      showPassword ? "Hide password" : "Show password"
                    }
                  >
                    {showPassword ? (
                      <EyeOffIcon className="size-4" />
                    ) : (
                      <EyeIcon className="size-4" />
                    )}
                  </InputGroupButton>
                </InputGroupAddon>
              </InputGroup>
            </Field>

            <FancyButton type="submit" className="h-10 mt-1">
              {isSignIn ? "Sign In" : "Create Account"}
            </FancyButton>
          </form>

          <p className="text-center text-sm text-muted-foreground">
            {isSignIn ? "Don't have an account?" : "Already have an account?"}{" "}
            <Button
              type="button"
              variant="link"
              className="h-auto p-0"
              onClick={handleModeToggle}
            >
              {isSignIn ? "Create account" : "Sign in"}
            </Button>
          </p>
        </div>

        <div className="hidden lg:flex lg:flex-col lg:justify-end lg:p-12">
          <div className="mt-auto flex flex-col gap-6">
            <p className="text-lg leading-relaxed text-foreground">
              &ldquo;Signing up took less than 30 seconds. I was{" "}
              <span className="font-medium text-primary">in my dashboard</span>{" "}
              running Grad-CAM cattle skin diagnostics before my coffee even
              cooled down.&rdquo;
            </p>
            <div className="flex items-center gap-3">
              <Avatar className="size-10">
                <AvatarImage
                  src="https://images.unsplash.com/photo-1546445317-29f4545e9d53?q=80&w=400&auto=format&fit=crop"
                  alt="Bovine Clinical Research"
                />
                <AvatarFallback>KC</AvatarFallback>
              </Avatar>
              <div>
                <p className="text-sm font-semibold text-foreground">
                  Kuvalesh CD
                </p>
                <p className="text-xs text-muted-foreground">
                  LSD AI Clinical Suite Lead
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>
    </main>
  );
}

export default SignUp;
