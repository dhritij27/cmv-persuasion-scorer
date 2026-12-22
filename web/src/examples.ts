export const EXAMPLE_OP =
  "CMV: Public transit should be free. Fares are a regressive tax on poor riders, and making transit free would increase ridership and cut traffic.";

export const EXAMPLES: { label: string; reply: string }[] = [
  {
    label: "Blunt",
    reply:
      "This is obviously wrong. Nothing is ever free, someone always pays. Clearly you haven't thought about this.",
  },
  {
    label: "Okay",
    reply:
      "Free transit sounds nice but the money has to come from somewhere. Cities need fare revenue to run buses, and if you take it away the service will get worse.",
  },
  {
    label: "Engaged",
    reply:
      "I agree that fares hit poor riders hardest, but I think free transit is the wrong fix for that.\n\nWhen Tallinn made transit free, ridership rose only modestly, and most of the new riders were people who previously walked or biked, not drivers. That suggests fares aren't really what keeps drivers off transit; frequency and reliability are.\n\nFares also fund a meaningful share of operating budgets in many cities, so removing them could mean fewer buses, which would hurt exactly the poor riders you care about. A targeted program, like reduced fares for low-income riders, gets you most of the equity benefit while keeping the revenue that pays for better service.\n\nWould that address your main concern, or is universal free transit important to you for other reasons?",
  },
];
