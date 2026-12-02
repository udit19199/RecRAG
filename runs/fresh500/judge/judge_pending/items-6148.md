Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=0768bb02dcf165cc ===
Gold sentences and facts:
Sentence 0: For bettors, where there is hype, there's also an opportunity to make some money.
  Fact 0.0: For bettors, there is hype.
  Fact 0.1: Where there is hype, there is also an opportunity for bettors to make some money.
Sentence 1: Bettors can choose from various options: betting on the winning team, outcomes of individual matches, or prop bets such as which team scores highest in a round, who makes more birdies, or even the best-dressed team captain.
  Fact 1.0: Bettors can choose from various options.
  Fact 1.1: One option is betting on the winning team.
  Fact 1.2: Another option is betting on the outcomes of individual matches.
  Fact 1.3: Another option is prop bets.
  Fact 1.4: Prop bets include betting on which team scores highest in a round.
  Fact 1.5: Prop bets include betting on who makes more birdies.
  Fact 1.6: Prop bets include betting on the best-dressed team captain.

Retrieved items:
<item 1>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
Golf betting has surged in popularity. That’s especially true for live golf betting, which allows fans to bet on every shot and hole for PGA Tour events, The
Match, the Ryder Cup, and more.

Sports betting apps and live streaming have made betting on golf easier and more exciting than ever. With just a few taps, you can bet on golfers live as the
round unfolds.

Below, see our ranking of the best golf betting sites plus some more essential information to get started with online golf betting.

Best golf betting apps

Here are some top sportsbook apps for golf betting in the US and what they offer.

DraftKings Sportsbook: DraftKings is a popular app for golf betting, offering various markets and props for PGA Tour events and major championships. It provides
odds and props for markets such as tournament winners; top 5, 10, and 20 finishes; and matchup betting. DraftKings also allows live betting on individual holes
and shots during the tournament.
</item 1>

<item 2>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
A dual bet where one part is on the golfer to win outright and the other is for them to finish within a set range of places, often top 5 or top 10. First-Round
Leader: Bet on who will lead after the first round.

Bet on who will lead after the first round. Top 10/Top 20 Bets: Wager on a golfer to finish within the top 10 or 20 players.

Wager on a golfer to finish within the top 10 or 20 players. Win/Place Bets: Similar to each-way bets, but might cover more places.

Similar to each-way bets, but might cover more places. Matchup Bets: Pick which golfer from a specific pair will have the better tournament performance.

Pick which golfer from a specific pair will have the better tournament performance. Group Matchups: Bet on which golfer from a pre-selected group will fare
best.

Bet on which golfer from a pre-selected group will fare best.
</item 2>

<item 3>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
DraftKings also allows live betting on individual holes and shots during the tournament. FanDuel Sportsbook: FanDuel is another great app for golf betting,
offering a wide range of markets and props for PGA Tour events and major championships. Some of its golf odds and props include top-20 finishes, head-to-head
matchups, and first-round leaders. It also covers international golf events such as the DP World Tour and the Ryder Cup. BetMGM Sportsbook: BetMGM is a reliable
app for golf betting, providing various markets and props for PGA Tour events and major championships. Its offerings include event winners, top finishers, and
hole-in-one props. Like DraftKings and FanDuel, BetMGM offers live betting options for golf. Caesars Sportsbook: Caesars is a well-known company in the sports
betting world and offers a user-friendly platform for golf betting.
</item 3>

<item 4>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
29-March 3 The Classic in The Palm Beaches

March 7-10 Arnold Palmer Invitational

March 14-17 The Players Championship

The Players Championship March 21-24 Valspar Championship

Valspar Championship March 28-31 Texas Children's Houston Open

April 4-7 Valero Texas Open

April 11-14 The Masters

April 18-21 RBC Heritage

April 18-21 Corales Puntacana Championship (opposite field)

Corales Puntacana Championship (opposite field) April 25-28 Zurich Classic of New Orleans

May 2-5 AT+T Byron Nelson

May 9-12 Wells Fargo Championship

May 9-12 Myrtle Beach Classic (opposite field)

May 16-19 PGA Championship (Valhalla)

May 23-26 Charles Schwab Challenge

May 30-June 2 RBC Canadian Open

June 6-9 The Memorial Tournament

June 13-16 U.S.
</item 4>

<item 5>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
Always gamble responsibly and stay informed about the regulations specific to your state.

How does golf betting work?

Betting on golf can look many different ways. In professional sports betting, bets are typically placed on professional tournaments, including PGA and DP World
Tour events.

Here are some popular golf betting options:

Bet to Win: Pick a specific golfer to win the entire tournament.

Pick a specific golfer to win the entire tournament. Betting Against the Field: Wager on a golfer to outperform the rest of the players.

Wager on a golfer to outperform the rest of the players. Head-to-Head Bets: Choose between two golfers, betting on which one will finish with a superior score.

Choose between two golfers, betting on which one will finish with a superior score. Each-Way Bets: A dual bet where one part is on the golfer to win outright
and the other is for them to finish within a set range of places, often top 5 or top 10.
</item 5>

<item 6>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
Each has its unique course challenges and attributes, leading to many betting opportunities. Here are some of the most popular betting markets for these events:

To win

Top 5, 10, 20, etc.

Head-to-head matchups

Nationality

First round leader

Hole-in-one props

Top amateur

Bet on the Ryder Cup or Presidents Cup

Betting on team golf events, such as the Ryder Cup and the Presidents Cup, offers a thrilling twist to tournament viewing. Bettors can choose from various
options: betting on the winning team, outcomes of individual matches, or prop bets such as which team scores highest in a round, who makes more birdies, or even
the best-dressed team captain.

When placing bets on these events, evaluating each team's strengths and weaknesses is vital. Factors to consider include recent player form, their history on
the event's course, and any potential impacts like injuries.

Related Pages:
</item 6>

<item 7>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
Bet on which golfer from a pre-selected group will fare best. Nationality Bets: Wager on a winning golfer hailing from a certain country.

Wager on a winning golfer hailing from a certain country. Prop Bets: These are special bets, like predicting whether a golfer will score a hole-in-one.

Live betting on golf

Live betting offers the opportunity to bet on golf tournaments as they unfold. Some of the main live betting options encompass betting on the overall tournament
victor, winners of individual rounds, and direct head-to-head matchups.

Using a sportsbook app streamlines this process and gives you immediate access to fluctuating odds and real-time odds.

The most lucrative live bets in golf often revolve around backing players who've had a slow start but have the talent to stage a comeback.

The live odds set by sportsbooks for golf events are determined by continually evaluating player performance alongside considerations such as course dynamics,
prevailing weather, and player stamina.
</item 7>

<item 8>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
To Travis and Taylor, "Welcome to New York." It's been waiting for you. Well, actually, the swamps of northern New Jersey have. Enjoy the traffic and a look at
the famous skyline.

For bettors, where there is hype, there's also an opportunity to make some money. FanDuel has released a special prop bets menu, cleverly called "Prop Stars"
for the Swift-inspired wagers. Here's a look at how you can catch some cash in prime time.

MORE: Jets vs. Chiefs betting preview

FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4

Top of the Charts: Travis Kelce to have the Most Receiving Yards in the Game (+140)

The Jets know that Kelce is trouble long before he even walks in. If they want any chance in this game, they'll have to slow down No. 87.
</item 8>

<item 9>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
It has a wide range of bets for the PGA Tour and other major events, such as winning margin, top finishes, and live betting props. Caesars is known for its
strong selection of bets and live betting interface.

These sportsbook apps offer various options for golf enthusiasts to enjoy betting on the sport, including pre-event and live betting opportunities.

How to download a golf betting app

To download and use a sports betting app in the US, follow these steps:

Select a Sports Betting App: Choose a sports betting app available in your state. Some common options include DraftKings, FanDuel, and BetMGM. Ensure you access
trusted sources or official websites to get the most reliable links and bonuses. Register for an Account: Fill in the required details, such as your name, date
of birth, and email address; then, agree to the terms and conditions. Download the App: Download the app onto your smartphone or tablet from the App Store (for
iOS devices) or the Google Play Store (for Android).
</item 9>

<item 10>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
If it's unavailable in your designated app store, consider downloading it directly from the sportsbook's official website. Claim Any Bonuses: Many apps offer
introductory sports betting bonus & promo codes. If there's a specific code needed, ensure you have it handy. Deposit Funds: Add funds once you've set up your
account. Most apps provide multiple deposit methods such as credit/debit cards, e-wallets like PayPal, or bank transfers. Start Betting: Now, with a funded
account, you can begin betting on various sports. Browse through the app to understand the odds and markets available before placing bets to ensure the best
value. Follow the Rules: Remember that to place bets using an app, you must be within the state where the app is licensed. Furthermore, you must meet the legal
age requirement, often 21 years old, and adhere to all local and federal sports betting regulations.

Always gamble responsibly and stay informed about the regulations specific to your state.

How does golf betting work?
</item 10>
=== END ITEM id=0768bb02dcf165cc ===

=== ITEM id=dc2ae1ca3fc880f7 ===
Gold sentences and facts:
Sentence 0: Epic will also suggest that Google hid items from discovery by allowing execs and employees to have “off the record” chats, but Google will counter this as well, saying it has provided the court with thousands of chat logs and millions of documents.
  Fact 0.0: Epic will suggest that Google hid items from discovery by allowing execs and employees to have 'off the record' chats
  Fact 0.1: Google will counter this, saying it has provided the court with thousands of chat logs
  Fact 0.2: Google will say it has provided the court with millions of documents
Sentence 1: In blog posts and press materials, Google touted Gemini’s superior architecture and capabilities, claiming that the model meets or exceeds the performance of other leading gen AI models like OpenAI’s GPT-4.
  Fact 1.0: Google touted Gemini's superior architecture in blog posts and press materials
  Fact 1.1: Google touted Gemini's capabilities in blog posts and press materials
  Fact 1.2: Google claimed Gemini meets or exceeds the performance of other leading gen AI models
  Fact 1.3: OpenAI's GPT-4 is one of those other leading gen AI models
Sentence 2: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 2.0: The case was filed by Arkansas-based publisher Helena World Chronicle
  Fact 2.1: The case argues Google 'siphons off' news publishers' content
  Fact 2.2: The case argues Google siphons off news publishers' readers
  Fact 2.3: The case argues Google siphons off news publishers' ad revenue
  Fact 2.4: The case argues these actions are done through anticompetitive means

Retrieved items:
<item 1>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
Google will say that every Samsung Galaxy phone has “a competing app store right there on the homescreen,” even though Google apparently tried to quash that
store, too, fearing it could cost the company billions.

We caught Google trying to play the China card in a pre-briefing with press, reminding us that Epic is 40 percent owned by Chinese company Tencent — even though
Google itself allegedly considered teaming up with Tencent to eliminate the Epic threat. While the parties can’t argue it in court, Google can attempt to subtly
play the China card: “Google may ask a witness once about Tencent’s domicile,” reads one of Judge Donato’s orders.

In the same press briefing, Google suggested to journalists that Epic should have joined the company’s “User Choice Billing” program if it wanted an alternative
payment system, instead of suing. But that program didn’t exist until 2022, long after the lawsuit, and it only knocks 4 percentage points off Google’s fee.

When should we expect a jury verdict?
</item 1>

<item 2>
Graph query row:
article: News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line
published: 2023-12-15T17:56:02+00:00
publisher: TechCrunch
publisherArticleAllegations: ['anticompetitive behavior', 'U.S. antitrust law', 'Sherman Act', 'question-and-answer technologies', 'misappropriation of
Publishers’ content', 'app store antitrust issues', 'digital ad technologies', 'Clayton Act', 'search and search advertising', 'digital news and reference
publishing', 'class-wide monetary and injunctive relief', 'free marketplace of ideas', 'free press', 'antitrust', 'consumers', 'AI', 'AI technologies',
'artificial intelligence', 'labor']
comparisonArticle: What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today
comparisonPublished: 2023-11-06T16:47:11+00:00
comparisonPublisher: TechCrunch
EpicGamesArticleAllegations: ['U.S. antitrust law', 'Sherman Act', 'California’s anticompetitive laws', 'Cartwright Act', 'Unfair Competition Law',
'distribution of apps to Android users', 'payment processing solutions for content inside Android apps', 'Anti-Fragmentation Agreements', 'App store
competition', 'antitrust battle', 'anti-competitive practices', 'Sideloading', 'Security risks', 'Off-the-record chats', 'Chat logs and documents provided to
the court', 'Play Store access and payment', 'search monopoly', 'antitrust', 'competition']
sharedAllegations: ['U.S. antitrust law', 'Sherman Act', 'antitrust']
publisherArticleOnlyAllegations: ['anticompetitive behavior', 'question-and-answer technologies', 'misappropriation of Publishers’ content', 'app store
antitrust issues', 'digital ad technologies', 'Clayton Act', 'search and search advertising', 'digital news and reference publishing', 'class-wide monetary and
injunctive relief', 'free marketplace of ideas', 'free press', 'consumers', 'AI', 'AI technologies', 'artificial intelligence', 'labor']
EpicGamesArticleOnlyAllegations: ['California’s anticompetitive laws', 'Cartwright Act', 'Unfair Competition Law', 'distribution of apps to Android users',
'payment processing solutions for content inside Android apps', 'Anti-Fragmentation Agreements', 'App store competition', 'antitrust battle', 'anti-competitive
practices', 'Sideloading', 'Security risks', 'Off-the-record chats', 'Chat logs and documents provided to the court', 'Play Store access and payment', 'search
monopoly', 'competition']
GoogleAccusations: ['anticompetitive behavior', 'U.S. antitrust law', 'Sherman Act', 'misappropriation of Publishers’ content', 'digital ad technologies',
'anti-competitive practices', 'search monopoly', 'antitrust', 'monopoly', 'anti-competition law', 'systematically destroying chats', 'anticompetitive conduct',
'antitrust law', 'unlawful monopoly', 'making potential evidence disappear', 'illegal tying', 'Android app distribution', 'Android in-app payment processing',
'deleting potentially incriminating messages']
</item 2>

<item 3>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
SGE, it argues, offers web searchers a way to seek information in a conversational mode, but ultimately keeps users in Google’s “walled garden” as it
“plagiarizes” their content. Publishers also can’t block SGE because it uses the same web crawler as Google’s general search service, GoogleBot.

Plus, it says Google’s Bard AI was trained on a dataset that included “news, magazine and digital publications,” citing both a 2023 report from the News Media
Alliance and a Washington Post article about AI training data for reference. (The Post, which worked with researchers at the Allen Institute for AI, had found
that News and Media sites were the third largest category of AI training data.)

The case points to other concerns, too, like changing AdSense rates and evidence of improper spoliation of evidence on Google’s part, by its destruction of chat
messages — an issue raised in the recent Epic Games lawsuit against Google over app store antitrust issues, which Epic won.
</item 3>

<item 4>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless. People have many ways to access information and news content today
– through publishers’ websites, dedicated apps, social media platforms, print papers and more. Google links people to publishers’ websites more than 24 billion
times each month – at no cost to them.”

The complaint is available below.

Helena World Chronicle, LLC v. Google LLC and Alphabet Inc by TechCrunch on Scribd

Editor’s note: This post was updated after publication with a statement provided by Google on Friday evening.
</item 4>

<item 5>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
The competitive landscape with other app stores, OEMs

The tech giant additionally plans to push back at Epic’s claims that it doesn’t have competition in the app store business. It will point out that not only does
the Play Store compete with Apple’s App Store, which the Ninth Circuit ruling in the Apple case agreed upon, too, but Android also supports competitive app
stores like Samsung’s Galaxy Store and Amazon’s Appstore.

Epic, however, will attempt to demonstrate that Google makes it hard for alternative app stores to succeed and reach consumers, noting that 90% of apps are
still downloaded through Google Play. And it will point out that Google bundles the Play Store with other Google apps that Android OEMs (original equipment
manufacturers) have to agree to in order to use Android.

Epic will also bring up “Anti-Fragmentation Agreements” (AFAs) that prevent the OEMs from modifying Android to allow for frictionless downloading of apps
outside of Google Play.
</item 5>

<item 6>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
In addition to damages, the suit is asking for an injunction that would require Google to obtain consent from publishers to use their website data to train its
general artificial intelligence products including Google’s own and those of rivals. It also asks Google to allow publishers who opt out of SGE to still show up
in Google search results, among other things.

The U.S. lawsuit follows an agreement Google reached last month with the Canadian government which would see the search giant paying Canadian media for use of
their content. Under the terms of the deal, Google will provide $73.5 million (100 million Canadian dollars) every year to news organizations in the country,
with funds distributed based on the news outlets’ headcount. Negotiations with Meta are still unresolved, though Meta began blocking news in Canada in August,
in light of the pressure to pay for the content under the new Canadian law.

The case also arrives alongside the filing of the U.S.
</item 6>

<item 7>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
On Monday, Fortnite publisher Epic Games will drag a tech giant into court, alleging that its mobile app store is an illegal monopoly. You may be feeling some
déjà vu!

After all, didn’t Epic already go to trial with Apple, resulting in a ruling where Apple (mostly) won? Didn’t Epic fail to #FreeFortnite with its Llamacorn
legal gambit? Didn’t that all happen years ago? What are we doing here again?

The short answer: while Epic’s antitrust claims against Apple got their day in court, a similar lawsuit against Google never did. On November 6th, Epic v.
Google will finally go to trial... a mere 1,180 days after Epic originally sued.

Hi, I’m Sean, and I’ll be your guide to this whole delightful mess.

Update, December 15th, 2023: It’s basically over now. What happened? Read this, this, and this to get the whole picture.

Original story continues:

Llamacorn what now? What is happening?
</item 7>

<item 8>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
It will note this process is streamlined and helps keep users safe. But Epic will claim that this process is made to be overly difficult for end users, with
multiple steps involved and “scare screens” that warn users of the security risks involved with sideloading.

Epic will also suggest that Google hid items from discovery by allowing execs and employees to have “off the record” chats, but Google will counter this as
well, saying it has provided the court with thousands of chat logs and millions of documents.

The tech giant will ultimately push the notion that this case isn’t about competition, but about money — that is, Epic Games wants to reach the Play Store’s 2.5
billion users without having to pay.

“Android’s choice and flexibility work well for consumers and developers of all sizes.
</item 8>

<item 9>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
Epic Games will specifically reference one agreement it had made with the OEM OnePlus, to make Epic games available on its devices through the Epic Games app.
But OnePlus had to cancel the deal over concerns that the arrangement would have it bypassing the Google Play Store. The case will also examine a deal between
Google and Samsung that Epic says was designed to prevent the Galaxy Store from being a competitive threat and require Google Play Billing on apps distributed
by Samsung.

Epic will argue Google’s developer agreements are anti-competitive

A second set of agreements Epic will highlight are those between Google and Android app developers themselves. One such program, the “Project Hug” initiative, a
part of the Google Games Velocity Program, will be cited as an example of where Google paid competitors not to distribute their apps on Android outside of the
Play Store by targeting those that were most at risk of attrition from Play, then approaching them with a monetary offer.
</item 9>

<item 10>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
“When a user searches for information on a topic, Google displays a ‘Knowledge Panel’ to the right of the search results. This panel contains a summary of
content drawn from the Knowledge Graph database,” the complaint states. “Google compiled this massive database by extracting information from Publishers’
websites — what Google calls ‘materials shared across the web’ —and from ‘open source and licensed databases,'” it says.

By 2020, the Knowledge Graph had grown to 500 billion facts about 5 billion entities. But much of the “collective intelligence” that Google tapped into was
content “misappropriated from Publishers,” the complaint alleges.

Other Google technologies, like “Featured Snippets” where Google algorithmically extracts answers from webpages, were also cited as shifting traffic away from
publishers’ websites.

More importantly, perhaps, is the suit’s tackling of how AI will impact publishers’ businesses. The problem was recently detailed in a report on Thursday by The
Wall Street Journal, which led with a shocking statistic.
</item 10>

<item 11>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
To make its case, Epic plans to bring claims under Sections 1 and 2 of U.S. antitrust law, the Sherman Act, as well as California’s anticompetitive laws, the
Cartwright Act, and the Unfair Competition Law. It will attempt to argue that Google restrains competition within two separate markets, including the
distribution of apps to Android users and the market for payment processing solutions for content inside Android apps.

Google argues its commissions aren’t just tied to billing, but offers discount for third-party billing options

Today, Google requires apps to use its own first-party billing system, and charges app developers a 15% to 30% commission on the sales it processes.

However, Google will counter Epic’s arguments by pointing out that it has rolled out a new option for app developers called User Choice Billing, which Epic has
declined to use.
</item 11>

<item 12>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
First, Epic announced it was bypassing Apple and Google’s app store fees. It deployed a hotfix update to Fortnite without either company’s knowledge, letting
you purchase V-Bucks directly through its own payment processing option at a discount. Apple and Google almost immediately reacted by kicking Fortnite off their
app stores for breaking the rules.

Then: surprise! Epic was ready and waiting with two lawsuits and an attack ad, depicting a Fortnite hero throwing a unicorn-llama hammer into a giant screen
reminiscent of Apple’s famous “1984” Macintosh ad.

It was a striking publicity blitz followed by a lot of slow-moving court proceedings. While the Apple lawsuit went to court in 2021, the Google one was delayed
again and again. A ruling came down for the Apple trial that September, and it was mostly decided in Apple’s favor, though both parties are waiting for the
Supreme Court to potentially weigh in. Meanwhile, the machinations for its fight against Google continued, and now…

It is time for trial number two.
</item 12>

<item 13>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
Match may have settled its antitrust lawsuit with Google last week, but Fortnite maker Epic Games is still set to go to trial with the tech giant today,
November 6, in hopes of convincing a jury that Google engages in anticompetitive behavior with regard to its Android app store, Google Play, and its commission
structure. This case will differ slightly from Epic’s battle with Apple on the same topic because, this time, Epic can’t allege there’s no other way to load
apps onto Android devices, as it could with Apple, because Android does allow for sideloading apps. Though Epic will suggest Google makes that process
cumbersome, the bulk of its arguments will center around what it believes are anticompetitive agreements between Google and device manufacturers and developers.

The precedent Epic’s case will rely on is a Microsoft case where courts found Microsoft to have a monopoly over the operating system and were abusing it, making
it hard for users to download alternative browsers, like Netscape, on Windows devices.
</item 13>

<item 14>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
“Android’s choice and flexibility work well for consumers and developers of all sizes. We look forward to making our case in court as we fight to keep our users
safe from harm, partner with developers to grow their businesses, and keep the Android ecosystem thriving and healthy for everyone,” reads a Google blog post by
Wilson White, VP, Government Affairs & Public Policy.

Epic’s lawsuit originally involved Match and several U.S. attorneys general, but Google reached a settlement with the latter last month and with Match last
week. Epic will now fight the antitrust battle on its own. The lawsuit, held in the U.S. District Court in California’s Northern District, will include
testimony from a number of Google and Android execs, including CEO Sundar Pichai, and Epic Games CEO Tim Sweeney, as well as Apple, Netflix and other Android
developers.

Google is also involved in another antitrust lawsuit with the Department of Justice over its alleged search monopoly.
</item 14>

<item 15>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
But if you do want to see a vision of a future that Epic would accept, look no further than this letter it sent to state attorneys general — laying out a
settlement that would basically prohibit Google from doing the anticompetitive things that Epic claims it did.

There’s also this tweet from Sweeney:

Google wouldn’t tell The Verge if it’s offered Epic any kind of settlement yet.

Why if I just want the dirty laundry on both these companies? You promised dirt...

Oh, it could get good.

The allegations made before trial suggest Google was playing loads of dirty tricks with names like “Project Hug,” “Project Agave,” and “Project Banyan”, with
Epic claiming it’s seen evidence Google was paying off game developers and phone makers not to abandon its app store — to the tune of hundreds of millions of
dollars. Google allegedly even toyed with the idea of buying Epic to keep Fortnite from inspiring other game developers to abandon ship.

Plus, there’s evidence Google deleted potentially incriminating messages to keep them out of a court’s hands.
</item 15>

<item 16>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
The case also arrives alongside the filing of the U.S. Justice Department’s lawsuit against Google for monopolizing digital ad technologies, and references the
2020 Justice Department’s civil antitrust suit over search and search advertising (which are different markets from digital ad technologies in the more recent
suit).

“The anticompetitive effects of Google’s scheme cause profound harm to competition, to consumers, to labor, and to a democratic free press,” reads an
announcement posted to the website of the law firm handling the case, Hausfeld.

“Plaintiff Helena World Chronicle, LLC invokes the Sherman Act and Clayton Act to seek class-wide monetary and injunctive relief to restore and ensure
competition for digital news and reference publishing and set up guardrails to preserve a free marketplace of ideas in the new era of artificial intelligence,”
it states.

A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless.
</item 16>

<item 17>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
Epic, meanwhile, lost its antitrust battle with Apple and is now asking the Supreme Court to weigh in.
</item 17>

<item 18>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
Didn’t other parties sue Google too?

They did! And then, they all settled. All 50 state attorneys general and a number of consumers have tentatively settled with Google over app store antitrust
claims, though it’s not clear what the deal might include.

Match Group, the company behind Tinder, Match.com, OkCupid and other dating apps, just reached a surprise last-minute settlement too, one that makes it sound
like Match effectively gave up.

Epic stands alone.

Could we get a settlement between Google and Epic as well?

Epic seems to have no interest in settling as long as the “Google tax” exists, and the company’s repeatedly said it’s not interested in cash. So far, the
company’s been willing to push these cases all the way through multiple appeals, cost be damned.

It’s not clear what Google could proactively offer that would satisfy Epic, since CEO Tim Sweeney has also publicly suggested that Google would simply
circumvent any settlement it offers.
</item 18>

<item 19>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A new class action lawsuit filed this week in the U.S. District Court in D.C. accuses Google and parent company Alphabet of anticompetitive behavior in
violation of U.S. antitrust law, the Sherman Act, and others, on behalf of news publishers. The case, filed by Arkansas-based publisher Helena World Chronicle,
argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means. It also specifically cites new AI
technologies like Google’s Search Generative Experience (SGE) and Bard AI chatbot as worsening the problem.

In the complaint, Helena World Chronicle, which owns and publishes two weekly newspapers in Arkansas, argues that Google is “starving the free press” by sharing
publishers’ content on Google, losing them “billions of dollars.”

In addition to new AI technologies, the suit points to Google’s older question-and-answer technologies, like the “Knowledge Graph” launched in May 2012, as part
of the problem.
</item 19>

<item 20>
The Epic v. Google trial may come down to simple v. complicated (The Verge, 2023-11-07T15:00:40+00:00)
The upshot for consumers, Epic’s earlier legal filings have suggested, is that we pay higher prices for apps than we would if there were more competition and /
or lower app store and payment processing fees. But while this will probably come up later in the trial, Epic chose to focus more on simply painting Google as
the bad guy on day one.

It’s not clear how much of that evidence will hold up on closer examination. That $360 million, for instance, refers to an alleged payment that kept Activision
from opening an app store that could compete with Google Play. But Activision told The Verge in 2022 that it “never entered into an agreement that Activision
would not open its own app store” — and Google is now, it says, armed with the evidence to prove it. On Monday, Epic’s attorney admitted Google “was too clever”
to draw up contracts that specifically forced developers not to compete with the Play Store. The overall narrative is compelling, though — and I’m not sure
Google’s opening statement countered it.
</item 20>
=== END ITEM id=dc2ae1ca3fc880f7 ===

=== ITEM id=94c3615c0aeba1c4 ===
Gold sentences and facts:
Sentence 0: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 0.0: The case was filed by Arkansas-based publisher Helena World Chronicle.
  Fact 0.1: The case argues that Google "siphons off" news publishers' content, their readers and ad revenue through anticompetitive means.
Sentence 1: “Certainly there wasn’t a valid alternative to Google at the time,” Cue said.
  Fact 1.0: Cue said there was not a valid alternative to Google at the time.

Retrieved items:
<item 1>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
Bellshaw asked Cue to review some of Apple’s financial filings. Isn’t it true that the ISA represents a significant portion of Apple’s profits, she asked? Cue
said that’s not how Apple looks at it because it doesn’t account for all the work Apple did to make its platform so appealing that an agreement like this could
work as well as it does.

Later, after a closed session in the courtroom and a break for lunch, Google lawyer John Schmidtlein led Cue through a history of the Google / Apple
partnership, and a history of the Safari browser. Cue noted that Safari’s combination of URL and search bar was a user interface innovation, and the seamless
Google integration was part of what made it work. In early promotional materials for Safari, Schmidtlein pointed out, the Google integration was nearly always
mentioned.
</item 1>

<item 2>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
Eddy Cue, in a dark suit, peered down at the monitor in front of him. The screens in the Washington, DC, courtroom had briefly malfunctioned and left witnesses
with only binders, but now the tech was up and running — showing an image of three iPhones, each demonstrating a part of the phone’s setup process. Cue squinted
down at the screen.

“The resolution on this is terrible,” he said. “You should get a Mac.” That got some laughs in an otherwise staid and quiet courtroom. Judge Amit Mehta,
presiding over the case, leaned into his microphone and responded, “If Apple would like to make a donation…” That got even bigger laughs. Then everybody got
back down to business.

Cue was on the stand as a witness in US v. Google, the landmark antitrust trial over Google’s search business.
</item 2>

<item 3>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
SGE, it argues, offers web searchers a way to seek information in a conversational mode, but ultimately keeps users in Google’s “walled garden” as it
“plagiarizes” their content. Publishers also can’t block SGE because it uses the same web crawler as Google’s general search service, GoogleBot.

Plus, it says Google’s Bard AI was trained on a dataset that included “news, magazine and digital publications,” citing both a 2023 report from the News Media
Alliance and a Washington Post article about AI training data for reference. (The Post, which worked with researchers at the Allen Institute for AI, had found
that News and Media sites were the third largest category of AI training data.)

The case points to other concerns, too, like changing AdSense rates and evidence of improper spoliation of evidence on Google’s part, by its destruction of chat
messages — an issue raised in the recent Epic Games lawsuit against Google over app store antitrust issues, which Epic won.
</item 3>

<item 4>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
Cue is one of the highest-profile witnesses in the case so far, in part because the deal between Google and Apple — which makes Google the default search engine
on all Apple devices and pays Apple billions of dollars a year — is central to the US Department of Justice’s case against Google.

Cue had two messages: Apple believes in protecting its users’ privacy, and it also believes in Google. Whether those two statements can be simultaneously true
became the question of the day.

Apple is in court because of something called the Information Services Agreement, or ISA: a deal that makes Google’s search engine the default on Apple’s
products. The ISA has been in place since 2002, but Cue was responsible for negotiating its current iteration with Google CEO Sundar Pichai in 2016. In
testimony today, the Justice Department grilled Cue about the specifics of the deal.

When the two sides renegotiated, Cue said on the stand, Apple wanted a higher percentage of the revenue Google made from Apple users it directed toward the
search engine.
</item 4>

<item 5>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
This is where Bellshaw began to press on how exactly Apple decided Google had the best product. She asked Cue if Apple believes user privacy is important, to
which he said, “Absolutely.” Then, she showed a series of emails and slides in which Cue and Apple railed against Google’s privacy policies. Cue readily agreed.
“We’ve always thought we had better privacy than Google,” he told Bellshaw. He said that one provision of the ISA with Google was that Google had to allow
people to search without logging in and that Apple has done things in Safari and around its platforms to make it harder for Google or anyone else to track
users.

Bellshaw never quite said it, but the DOJ’s implication seemed to be that, essentially, Google is a privacy menace anathema to everything Apple believes is
important to its users, but Apple gives it a central place in its platform because Google pays it so handsomely. Bellshaw asked Cue to review some of Apple’s
financial filings.
</item 5>

<item 6>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
He said there still isn’t one.

That question — whether Apple picked Google because it’s the most lucrative choice or the best product — was a key part of Cue’s testimony and, in fact, a key
part of the DOJ’s entire case against Google. The Justice Department is focused on the deals Google makes — with Apple but also with Samsung and Mozilla and
many others — to ensure it is the default search engine on practically every platform.

Bellshaw asked Cue a number of questions about the iPhone setup process. Those three screenshots showed the Appearance screen that shows up when you first boot
up your iPhone so you can pick font sizes; the location-tracking prompt that appears when you open Maps; and the App Tracking Transparency pop-up that tells you
when an app wants to collect your data. Cue objected to all these things being considered part of setup, but Bellshaw’s point was that Apple offers its users a
choice about lots of things, big and small, and that search could be one of them.
</item 6>

<item 7>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
Discussion of specific numbers was reserved for closed court sessions, but Cue wanted Apple to get a higher percentage, while Pichai wanted to keep the deal as
it was. They eventually compromised on some other number we weren’t told in court, and Google has been paying Apple that amount since.

“I always felt like it was in Google’s best interest, and our best interest, to get a deal done.”

Meagan Bellshaw, a Justice Department lawyer, asked Cue if he would have walked away from the deal if the two sides couldn’t agree on a revenue-share figure.
Cue said he’d never really considered that an option: “I always felt like it was in Google’s best interest, and our best interest, to get a deal done.” Cue also
argued that the deal was about more than economics and that Apple never seriously considered switching to another provider or building its own search product.
“Certainly there wasn’t a valid alternative to Google at the time,” Cue said. He said there still isn’t one.
</item 7>

<item 8>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
The amount that Google spent on homepage market share has been a fixing point in the trial. Earlier this month, the CEOs of Microsoft and DuckDuckGo testified
that their search engines would have been far more successful, even competitive with Google, had they been able to make similar deals with Apple. Microsoft CEO
Satya Nadella even said he was willing to spend $15 billion per year to get Bing into Apple’s default search, per The Information.

Google agreed not to promote Chrome to Safari users

As part of its search deal with Apple, Google agreed not to promote Chrome to Safari users, reports Bloomberg. Google would have been able to do this with
banners, pop-ups and other annoying means in other Google apps.

The agreement also meant that Apple never switched to a Google competitor or allowed users to choose their browser when setting up their iPhones.

Google tried to be preinstalled on iPhones

Pichai admitted to attempting to get Tim Cook to preinstall Google on every iOS device back in 2018, according to The Verge.
</item 8>

<item 9>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
But the questions put to Cue were the same ones the DOJ is going to keep asking: is Google really the best search engine, or is it just the one writing the
biggest checks? And if those checks went away, what would the search engine market look like? Cue said Apple’s never really thought about it. Google said Apple
would be silly to do so. And the Justice Department thinks it’s about time Apple starts doing so.
</item 9>

<item 10>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
The case also arrives alongside the filing of the U.S. Justice Department’s lawsuit against Google for monopolizing digital ad technologies, and references the
2020 Justice Department’s civil antitrust suit over search and search advertising (which are different markets from digital ad technologies in the more recent
suit).

“The anticompetitive effects of Google’s scheme cause profound harm to competition, to consumers, to labor, and to a democratic free press,” reads an
announcement posted to the website of the law firm handling the case, Hausfeld.

“Plaintiff Helena World Chronicle, LLC invokes the Sherman Act and Clayton Act to seek class-wide monetary and injunctive relief to restore and ensure
competition for digital news and reference publishing and set up guardrails to preserve a free marketplace of ideas in the new era of artificial intelligence,”
it states.

A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless.
</item 10>
=== END ITEM id=94c3615c0aeba1c4 ===
