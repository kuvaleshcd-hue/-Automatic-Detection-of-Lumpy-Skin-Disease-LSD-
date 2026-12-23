import * as React from "react";
import { cn } from "@/lib/utils";
import { Button, type ButtonProps } from "@/components/ui/button";

const FancyButton = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "default", ...props }, ref) => (
    <Button
      ref={ref}
      variant={variant}
      className={cn(
        "relative overflow-hidden bg-gradient-to-b from-blue-600 to-indigo-600 text-white shadow-elevated-sm hover:from-blue-500 hover:to-indigo-500 active:translate-y-px",
        className
      )}
      {...props}
    />
  )
);
FancyButton.displayName = "FancyButton";

export { FancyButton };
