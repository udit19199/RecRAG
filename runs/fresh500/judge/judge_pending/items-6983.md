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

=== ITEM id=17e1e9baffca8e76 ===
Gold sentences and facts:
Sentence 0: We urge you to read the requirements for any available promotions and offers before accepting them so you’re aware of any restrictions before betting.
  Fact 0.0: Readers should urge you to read the requirements for any available promotions and offers before accepting them
  Fact 0.1: Readers should be aware of any restrictions before betting
Sentence 1: Since you need your moneyline bet to win to claim the $150 in bonus bets, if you’re wagering on tonight’s MNF game, you’ll probably want to go with the favored Eagles.
  Fact 1.0: The $150 in bonus bets requires a moneyline bet to win
  Fact 1.1: If you are wagering on tonight's MNF game, you will probably want to go with the favored Eagles
Sentence 2: For bettors, where there is hype, there's also an opportunity to make some money.
  Fact 2.0: For bettors, where there is hype, there is also an opportunity to make some money

Retrieved items:
<item 1>
Best sportsbook bonus offers for NFL Monday Night Football Eagles vs. Seahawks: Claim over $5,000 in bonuses from Bet365, BetMGM, BetRivers, Caesars Sportsbook,
DraftKings and FanDuel  (Sporting News, 2023-12-18T21:00:03+00:00)
Place your first bet and, if it loses, BetRivers will refund the amount of the wager in bonus bets worth up to $100, $250 or $500, depending on your state.

Use our BetRivers bonus code SPORTSRIV and you’ll receive a Second Chance Bet worth up to $100 (for users in AZ, IA, OH and WV), $250 (available in CO and NJ)
or $500 (if betting from IL, IN, LA, MD, MI, PA and VA).

Caesars Sportsbook promo code NEWS1000 offers $1,000 First Bet On Caesars for Eagles vs. Seahawks MNF

Use our Caesars Sportsbook promo code NEWS1000 to register a new Caesars account and claim a First Bet bonus of up to $1,000.
</item 1>

<item 2>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
But Wilson doesn't have time to be the anti-hero, or villain, as traditionalists would say. He needs to flip the script and shake it off. The Jets need to let
him sling the ball around the field instead of worrying about the bad turnovers. They aren't winning this game 14-10, and they aren't winning anything if they
can't let their quarterback be who he is. Are we betting this? Absolutely not, but that would be one heck of a plot twist, right? Perhaps the script writers are
working overtime.

Our pick: Pass

Platinum Performance: Travis Kelce to Score 3+ TDs (+2500)

When it comes to Kelce's greatest hits, he prefers to save them for division rivals like the Raiders and Chargers. In your wildest dreams this bet might hit,
and it might happen in reality too.
</item 2>

<item 3>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
Player props could focus on how many points a player scores or how many rebounds he pulls down. These are typically provided in an over/under format.

Then, team props can range from which team will score the first bucket to the total points scored in a quarter to which team will lead at halftime. The
selection is often robust, especially when high-profile teams play.

Futures bets are exactly what their name implies: bets on events that will happen in the future. Common futures markets include:

and much more. You can usually bet on NBA futures odds throughout the year, including well before the season starts and throughout the regular season. The
further away from the event, the more likely you will find heavier odds in your favor.

Is NBA betting legal in the U.S.?

In the US, the landscape of sports betting, specifically NBA betting, has evolved considerably. While NBA betting is permitted, its legality varies across the
nation. The significant turning point came in 2018 when the US Supreme Court made a pivotal decision.
</item 3>

<item 4>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
They vary from player to team bets and lean heavily on the statistical side of the game. Some NBA prop examples include:

How many points a player will score

Number of assists or three-pointers a player will have

Which player will score the first basket of a game

You can also bet on team props, such as whether a team will lead at the end of a certain quarter or an over/under bet on the total number of points the team
will score in the game.

See more: NBA prop bets

NFL prop bets

The National Football League is the king of sports betting, and NFL betting sites have no qualms about showcasing every kind of possible bet type for it.

Bettors will find many prop bet opportunities, especially for the Super Bowl. During the regular season, one of the most popular prop bet options includes the
“anytime touchdown scorer” bet, where you can wager on a player to score a TD at any point in the game. Other prop bets can be focused on the team or even both
teams.
</item 4>

<item 5>
Thursday Night Football FanDuel Picks: NFL DFS lineup advice for Week 4 Lions-Packers single-game tournaments (Sporting News, 2023-09-26T21:53:00+00:00)
A winning lineup will likely feature a strong mix of stud fantasy contributors with 1x-1.6x boosts, as well as matchup-based sleepers with larger multipliers.
Each player is assigned a scoring multiplier based on their value as determined by SuperDraft. Users can roster any player in their lineup with no restrictions.

MORE: Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

Here are the most notable scoring rules for SuperDraft NFL contests: Half-point PPR, four-point passing TDs, two-point bonuses for 100 rushing yards, 100
receiving yards, and 300 passing yards.

MORE SUPERDRAFT DFS: How to play SuperDraft

Champion (+50% points): WR Amon-Ra St.
</item 5>

<item 6>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Use most of your budget on more stable bet types, such as moneylines, spreads, or totals. Focus only a small percentage of your bankroll on props.

We wouldn’t recommend using prop bets as your main bet type when building your strategy. Use most of your budget on more stable bet types, such as moneylines,
spreads, or totals. Focus only a small percentage of your bankroll on props. Exotic props are a guessing game: When large events like the Super Bowl roll
around, you’ll be inundated with exotic and entertaining prop bets. These are almost impossible to research, and pure guessing isn’t good for anyone’s bankroll
or betting strategy.

Prop bet examples for major sports

Every major sport with odds at the best sports betting apps will have prop bets. Below, we give examples of prop bets you might find when betting on major
American sports.

NBA prop bets

The NBA offers a wide range of prop bets. They vary from player to team bets and lean heavily on the statistical side of the game.
</item 6>

<item 7>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
The season of giving is here as we wind down the 2023 NFL season. We've already given you winners and losers, highs and lows, sleepers and busts, and a few
moments to forget, but we hope to keep giving you more of the positives to look back on as the season enters its final weeks. If you need to scratch that
fantasy itch with your season-long league coming to an end, look no further than our FanDuel DFS lineup for Week 14, which will ideally provide us with enough
cash to boost the economy this holiday season.

Before we break down our picks and strategy, here are the most notable scoring rules for FanDuel contests: four-point passing TDs and half-point PPR.
</item 7>

<item 8>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
MORE SUPERDRAFT DFS: How to play SuperDraft

QB: Justin Fields, Bears (Multiplier 1.2x)

RB: Christian McCaffrey, 49ers (Multiplier 1x)

RB: Joe Mixon, Bengals (Multiplier 1.3x)

WR: DJ Moore, Bears (Multiplier 1.25x)

WR: Michael Pittman Jr., Colts (Multiplier 1.2x)

WR: Mike Evans, Buccaneers (Multiplier 1.1x)

TE: Gerald Everett, Chargers (Multiplier 1.6x)

FLEX: RB Alvin Kamara, Saints (Multiplier 1.1x)

We're combining forces between our FanDuel and DraftKings lineup to build this week's aptly named SuperDraft lineup that features our Fields-Moore stack and
plenty of other players in great matchups who continue to produce at a high level each week.
</item 8>

<item 9>
2023 Kentucky online sports betting sites: Best legal sportsbooks, promos, bonuses, mobile apps, how to bet (CBSSports.com, 2023-10-13T21:17:17+00:00)
2. DraftKings Sportsbook: DraftKings offers a variety of betting markets and its rewards program caters especially to those who are daily fantasy sports
players. Rewards points are earned for most wagers and can be redeemed for free bets, merchandise, or DFS entries in any sport DraftKings offers. New customers
can bet $5 and receive $200 in free bets with their current promotion. The sportsbook is also known for its frequent and generous profit boosts that customers
can used on specific bet types, including Same Game Parlays.

3. FanDuel Sportsbook: FanDuel offers a complex wagering menu similar to its chief competitor, DraftKings. Live betting markets and SGPs are often enhanced with
specific profit boosts on the site and the interface is one of the cleanest and easiest to use among the offerings. Unlike its competitors though, FanDuel does
not offer a rewards program for its customers at this time.



4.
</item 9>

<item 10>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
Bettors would be in the green, and those wearing green would be the ones with red-ish, cartoon-like faces. Odds are, Wilson would have to be atrocious again
considering New York's defense isn't a pushover. The Jets often like to make games close, even when they seemingly have no business in doing so. Even if they
are steamrolled, a garbage time score is more than enough to ruin this wager.

Our pick: Pass

Opening Act: Travis Kelce First TD Scorer (+400)

Out of all the specials, this one is our favorite. The Chiefs will likely score first whether they get the opening kickoff or not. When we look at the Jets, we
see an offensive coordinator that somehow underrated Micah Parsons and a team that refuses to take the training wheels off their former gunslinging quarterback.
</item 10>

<item 11>
2023 Kentucky online sports betting sites: Best legal sportsbooks, promos, bonuses, mobile apps, how to bet (CBSSports.com, 2023-10-13T21:17:17+00:00)
FANDUEL

FanDuel was long known for its Daily Fantasy games, but is now a major player in sports betting with a wide variety of markets, sports and leagues so there are
more ways to win.

WHAT TO KNOW: FanDuel claims to be "America's #1 sportsbook" and offers a large menu of bet types.

FanDuel claims to be "America's #1 sportsbook" and offers a large menu of bet types. BETS & BOOSTS: FanDuel promotions include odds boosts, parlay insurance,
big win bonuses and more.



DRAFTKINGS

Also with roots in Daily Fantasy Sports, DraftKings has emerged to be another popular sportsbook that gives you more ways to "have skin in the game" and get
closer to the games you love.

WHAT TO KNOW: DraftKings has thousands of ways to bet on sports, including pick'em and props pools.
</item 11>

<item 12>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
These allow bettors to engage with games beyond simple outcomes. For those looking at the bigger picture, DraftKings provides futures bets. Fans can bet on
potential division victors or take a shot at predicting the next World Series champion.

See more:

FanDuel Sportsbook

FanDuel stands out as a top destination for MLB enthusiasts looking to bet daily. It offers the staple bets such as run lines, where you can bet on the margin
of victory, and totals, predicting the combined score of both teams.

FanDuel also has dozens of player props, allowing bettors to focus on individual performances, predicting stats like hits, home runs, or strikeouts.
Additionally, FanDuel presents an array of game props and futures bets, letting fans speculate on longer-term outcomes such as division champions or MVP
candidates.

See more:

BetMGM Sportsbook

BetMGM provides MLB aficionados with an expansive betting portfolio.
</item 12>

<item 13>
Best sportsbook bonus offers for NFL Monday Night Football Eagles vs. Seahawks: Claim over $5,000 in bonuses from Bet365, BetMGM, BetRivers, Caesars Sportsbook,
DraftKings and FanDuel  (Sporting News, 2023-12-18T21:00:03+00:00)
Monday Night Football closes out the NFL’s Week 15 tonight with a pair of teams desperately looking to snap losing streaks. The Eagles vs. Seahawks matchup
should be an exciting game, making it a great time to use our sportsbook bonus codes and links to sign up for new sports betting accounts and claim some
fantastic welcome offers.

Before tonight’s MNF kickoff in Seattle, just use our exclusive bonus codes at Bet365, BetMGM, BetRivers, Caesars Sportsbook, DraftKings and FanDuel to claim
more than $5,000 in bonuses.
</item 13>

<item 14>
NBA Prop Bets - Best Team and Player Props 2023/24 Season (Sporting News, 2023-10-02T23:49:35+00:00)
Pay attention to player and team news: Oddsmakers use various information to develop their lines for games and players, and you should, too. Keep tabs on player
news and injuries, when top players are being rested, how they performed in recent games, and more. You can find value in player and team props by gathering
information from multiple sources and tracking how players and their teammates perform. For example, if one of the starting guards is questionable for a game,
you might want to consider the other guard for increased points or assists since they’ll likely handle a heavier load.

Keep an eye on usage and minutes: Even slight increases to a player’s average minutes can make a difference when betting player props, especially later in the
season when aging veteran players tend to rest more. Keep yourself informed on usage and minutes trends for the players you’re considering betting on, and use
them to your advantage.
</item 14>

<item 15>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
The three main bet types—moneylines, point spreads, and totals—are constant in every major sport, but they don’t offer a lot in the way of variety. Prop bets
do. They can add interest to a game that may seem one-sided in the major markets. Larger sporting events, especially the Super Bowl, offer a massive variety of
bets, ranging from the typical to the exotic and everything in between. They are usually very easy to understand: Prop bets tend to ask a question of the
bettor. Will a specific player hit a home run? Will Team X have over/under 3.5 field goals in a game? Will Team Y give up a powerplay goal? Whatever the
question, prop bets are fairly easy to understand for the newcomer.

Cons

Props are difficult to research: Prop bets are so specific you’d think it would be easier to research them than other bet types, but the reality is that sports
are extremely volatile. You can never truly predict how an athlete or a team will perform.
</item 15>

<item 16>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
It's not glamorous, but they'll score again. Shutting out NFL teams is no easy task, but the Chiefs defense is much improved and the Jets look like a team that
doesn’t have a quarterback. Don’t consider it likely to hit, but +3400 wagers hardly ever are. Consider this a fun bet, unless you’re a Jets fan, and see how
long K.C. can keep NYC off the scoreboard. They might just do it for the entire game.

Our pick: Bet on it (with a small wager)
</item 16>

<item 17>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
Alongside the standard NBA odds you'd expect, FanDuel stands out with its expansive selection of NBA players and game props. It also has a unique feature
allowing users to create same-game parlays. This lets bettors combine NBA moneylines, totals, and props, crafting a personalized betting experience tailored to
their predictions and preferences.

Newcomers to FanDuel’s online sportsbook can typically claim $150 in bonus bets. They may offer three months of NBA League Pass to sweeten the deal further.
Claiming this promotion is straightforward: there's no need for a special FanDuel promo code. Prospective bettors must sign up, deposit, and place a $5 bet to
be eligible.

BetMGM Sportsbook for NBA betting

BetMGM is known for its comprehensive odds markets, and the online sportsbook, coupled with its intuitive betting app, caters to a vast range of betting markets
for all the premier sports. However, their NBA betting shines through as a significant highlight.
</item 17>

<item 18>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Traditional bet types, such as moneylines, where one bets on the outright winner; run lines, which focus on the margin of victory; and totals that predict
combined team scores, are all readily available.

For those who relish a deeper drop into the game, BetMGM has a deep lineup of player and team prop bets. Whether it's forecasting a player's strikeouts in a
game or predicting the cumulative runs scored by a team, there's something for every strategy.

For the long-term visionaries, BetMGM rolls out an impressive array of futures bets. Fans can place wagers on outcomes such as which team will clinch its
division or which player will be honored as the league's Most Valuable Player.

See more:

Caesars Sportsbook

Caesars has a comprehensive suite of MLB odds to elevate the game-watching experience. That includes run lines, predicting the margin of victory; totals, where
bettors forecast the combined scores; and player props, focusing on individual milestones such as hits, home runs, or RBIs.
</item 18>

<item 19>
FanDuel Picks Week 15: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-13T20:28:00+00:00)
For those unfamiliar, SuperDraft's DFS scoring involves point multipliers as opposed to traditional salary-capped or tiered contests. A winning lineup will
likely feature a strong mix of stud fantasy contributors with 1x-1.6x boosts, as well as matchup-based sleepers with larger multipliers. Each player is assigned
a scoring multiplier based on their value as determined by SuperDraft. Users can roster any player in their lineup with no restrictions.

MORE: Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

Here are the most notable scoring rules for SuperDraft NFL contests: Half-point PPR, four-point passing TDs, two-point bonuses for 100 rushing yards, 100
receiving yards, and 300 passing yards.
</item 19>

<item 20>
Best sportsbook bonus offers for NFL Monday Night Football Eagles vs. Seahawks: Claim over $5,000 in bonuses from Bet365, BetMGM, BetRivers, Caesars Sportsbook,
DraftKings and FanDuel  (Sporting News, 2023-12-18T21:00:03+00:00)
Top Sportsbook Bonuses Offer Promo Code Caesars Sportsbook Get $1,000 First Bet on Caesars NEWS1000 BetMGM $1,500 First Bet SPORTSPICK Bet365 First Bet Safety
Net up to $1,000 --or-- Bet $5, Get $150 in bonus bets TSNCO FanDuel Bet $5 on any moneyline, Get $150 in bonus bets if your team wins Click to claim DraftKings
Up to $1,200 in welcome offers Click to claim BetRivers 2nd chance bet up to $500 SPORTSRIV

Claim $5,000+ in sports betting bonuses for Eagles vs.
</item 20>
=== END ITEM id=17e1e9baffca8e76 ===

=== ITEM id=0563f33b4d9ffd53 ===
Gold sentences and facts:
Sentence 0: Users are also turning to Snapchat for information about Gaza as accusations of shadowbanning Palestinian content fuel distrust in platforms like Instagram and Facebook.
  Fact 0.0: Users are also turning to Snapchat for information about Gaza.
  Fact 0.1: Accusations of shadowbanning Palestinian content fuel distrust in Instagram.
  Fact 0.2: Accusations of shadowbanning Palestinian content fuel distrust in Facebook.
Sentence 1: Ed Ternan, whose 21-year-old son Charlie died in April 2020 after taking a counterfeit Percocet he bought on Snapchat, sees suing the platform as counterproductive.
  Fact 1.0: Ed Ternan has a 21-year-old son named Charlie.
  Fact 1.1: Charlie died in April 2020.
  Fact 1.2: Charlie died after taking a counterfeit Percocet.
  Fact 1.3: Charlie bought the counterfeit Percocet on Snapchat.
  Fact 1.4: Ed Ternan sees suing Snapchat as counterproductive.

Retrieved items:
<item 1>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
A hearing for that motion has been scheduled for 18 October.

But Section 230 only offers immunity to companies that have acted responsibly and taken precautions to prevent illegal activity from taking place on their
platforms, which Bergman says Snap hasn’t done. “It’s the world’s largest open-air drug market,” he said. “It was clearly designed with the intention of
allowing and encouraging nefarious activity with a lack of record.”

Snap did not respond to the Guardian’s request seeking comment prior to this story’s release. After publication, a spokesperson said that Snap works to “block
search results for drug-related terms” and redirects at-risk users to resources on the dangers of fentanyl. “We have great empathy for families who have
suffered unimaginable losses. At Snap, we are working hard to stop dealers from abusing our platform,” the spokesperson said.
</item 1>

<item 2>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
“Snapchat perpetuated this crisis,” she said.

Amy Neville, another parent in the suit, believes that Snapchat creates an aura of safety around an otherwise dangerous activity. She described her son
Alexander, who died at 14 after taking a counterfeit Oxycontin tablet he procured through the app, as sensitive, impulsive and curious about many things –
including drugs.

But he was also hesitant about putting himself in dangerous situations. And by using Snapchat, he was able to avoid an in-person meetup and have the pills
delivered straight to his door. “The old way of scary back-alley type transactions – Alexander would have never done that,” she said.

Not every parent feels the same way.

Ed Ternan, whose 21-year-old son Charlie died in April 2020 after taking a counterfeit Percocet he bought on Snapchat, sees suing the platform as
counterproductive. “It feels like looking backwards,” he said.
</item 2>

<item 3>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
The submission guidelines say that the company looks for “Snaps that provide a window into everyday life.”

Users are also turning to Snapchat for information about Gaza as accusations of shadowbanning Palestinian content fuel distrust in platforms like Instagram and
Facebook. Meta’s policies aren’t dissimilar to Snap’s Community Guidelines, which prohibit pornographic content, content that advocates or advances terrorism
and content that portrays gratuitous or graphic violence. Allegations of censorship against Snapchat aren’t as frequent as they are against Meta’s platforms,
but many users are still urging others to screen record Stories posted from Gaza in case they are taken down.

Some are also concerned that internet access in Gaza, which was partially restored after Israel imposed a communications blackout, will be cut again. TikTok
creator divergentredhed posted that she watched the blackout happen in real time on Snapchat.

“Right there in Gaza it was like a hotspot of Snapchat Stories. It was yellow and green and red … all of it just went dark. The entire Gaza Strip went dark
before my very eyes,” she said.
</item 3>

<item 4>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
Brooke Badger, 17, died of an overdose at her California home. Photograph: Courtesy

In California, where Brooke lived, fentanyl-related overdose deaths among 15- to 19-year-olds surged by nearly 800% between 2018 and 2021, according to data
from the California Overdose Surveillance Dashboard. Many are young victims poisoned by counterfeit pills that have been pressed to look like legitimate
prescription drugs, but that are laced with fentanyl, an opioid that is deadly even in granular quantities. Typically, those teenagers acquired what they
believed to be Percocet, Xanax or other pharmaceuticals online through social media.

In their grief, victims’ parents are motivated to end this crisis to prevent another family’s suffering while also giving meaning to their loss. Many have
launched awareness campaigns, founded educational programs and advocated for legislative change. And now, some parents are taking to the civil courts, targeting
the tech giants whose platforms facilitated their children’s purchases of pills that killed them.
</item 4>

<item 5>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
In April, the relatives of more than 65 victims, represented by the Social Media Victims Law Center, filed lawsuits against Snap, the parent company of Snapchat
– an app known for its disappearing messages features, and the platform used by the vast majority of the suit’s victims.

The suit claims Snapchat’s features facilitate practices like drug sales by connecting dealers to young customers while promising safety from legal
repercussions through anonymity. Chief among those designs is the promise that a message will disappear not only to fellow users, but also on the software’s
back end, says Matthew Bergman, the lead attorney on the case. It prevents law enforcement officials from seeing the activity of a dealer even after they have
been identified.

Other problematic features include notifying individuals when another person screenshots their post, the ability to geolocate fellow users and algorithms that
suggest new connections based on demographics.

In response, Snapchat filed a motion to dismiss the complaint, citing Section 230 of the Communications Decency Act, which protects online platforms from being
held responsible for the illegal actions of their users.
</item 5>

<item 6>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
At Snap, we are working hard to stop dealers from abusing our platform,” the spokesperson said.

Perla Mendoza, a parent in the suit, found that Snap did little to prevent illegal drug sales in the weeks and months after the death of her son, Daniel
(Elijah) Figueroa, who bought fentanyl-laced pills from a dealer on Snapchat. Even after she created her own account and found her son’s dealer posting images
with hundreds of pills, Mendoza’s reports to the help center went unanswered, and it took eight months for them to flag his account. “It was really
disheartening,” she said.

For Badger, removing a dealer’s account alone is insufficient. “They’ll just create another,” she said, emphasizing the need for structural reforms that clearly
warn young users of dealers’ predatory practices, or that make it so that drugs can’t be peddled to kids on the platform in the first place. “Snapchat
perpetuated this crisis,” she said.
</item 6>

<item 7>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
It forces her to relive horrifying moments again and again. “I don’t know what is worse, getting out and talking about it, or not talking about it,” she said.

But for her, as it does for many parents, suing Snap represents just one iron in the fire. While Mendoza works to spread awareness of the risks of fentanyl to
Spanish-speaking families, Neville travels to schools to share Alexander’s story and hosts monthly online meetings that empower young people to do peer-to-peer
youth outreach.

In doing so, she has learned that many parents and young people alike don’t know about the existence of counterfeit pills – something she desperately wishes she
had been aware of when her son was still alive. The night he died, Alexander had told his parents that he had been taking Oxycontin he got online, and that he
wanted help. Neville and her husband immediately called a rehab facility and made plans to take him there the following day, but didn’t think to take the pills
away.

“We thought we were doing everything right,” Neville said.
</item 7>

<item 8>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
A social social network network: Lauren reports that a former TikTok employee is building a social app for content creators to network and “spill the tea,” so
creators can help each other out making better, more engaging content.

X may go ad-free?: It appears that X (formerly Twitter) is testing three tiers of its Premium service, its CEO says. Under the hood, code shows one tier may be
ad-free. If it’s also troll free, please take my money right now.

Top reads on TechCrunch this week

A lot of amazing news on the site this week, but if we go by the raw numbers, here are the most popular stories — the ones that I didn’t already cover above,
that is.

Passwords? We don’t need no steenkin’ passwords: Passkeys are a phishing-resistant alternative to passwords that allow users to sign in to accounts using the
same biometrics or PINs they use to unlock their devices or with a physical security key. Google is now making it the default sign-in method for all users.
</item 8>

<item 9>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
Snap Map has served as an alternative source of eyewitness accounts during times of social unrest, as young people increasingly perceive news media reporting as
“biased.” Trust in legacy media is waning in younger generations — a 2022 Pew Research Center survey found that American adults under 30 trust information from
social media nearly as much as they trust information from national news outlets. A report conducted by the Knight Foundation earlier this year concluded that
perceptions of political bias in news have increased, and young people hold more negative perceptions of news media than their predecessors. Younger people also
consume the most online news, but report the lowest trust in national news outlets.

Although Snapchat isn’t immune to misinformation, it’s worth noting that spreading fake content via Our Story isn’t as easy as reposting a video on X or TikTok.
Users can upload content from their camera roll to their own Stories, but it won’t be eligible for Our Stories. Snap encourages users to “capture what’s
happening” around them to increase their chances of making it to Our Stories.
</item 9>

<item 10>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
“It feels like looking backwards,” he said.

Ternan, who did not join the suit, goes on to explain that losing his son – an energetic and fun-loving young man who was weeks away from graduating from UC
Santa Cruz – has forced himself to come to terms with the factors that came together to cause Charlie’s death. Ranging from the app and the dealer, to the
friends Charlie bought drugs alongside, to himself as a father. “What was my role as a parent?” Ternan asked.

A screenshot of pills being sold on Snapchat. Photograph: Courtesy

The conclusion he reached is one that looks beyond blame. With his wife, Ternan now works full time on initiatives to educate parents on the dangers of
fentanyl. He has even worked with Snap to promote awareness campaigns and find ways to make the app safer. “It’s been a very successful partnership,” Ternan
said.

Even for Neville, who is a plaintiff, going through the process of filing a lawsuit has been re-traumatizing.
</item 10>
=== END ITEM id=0563f33b4d9ffd53 ===

=== ITEM id=93e7eadaab052582 ===
Gold sentences and facts:
Sentence 0: 8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and giving the Fighting Irish the ball at their own 33.
  Fact 0.0: At 8:31 p.m., Jones was halted almost as soon as he picked up the handoff from Williams.
  Fact 0.1: JD Bertrand brought Jones down for a loss of four.
  Fact 0.2: JD Bertrand's tackle gave the Fighting Irish the ball at their own 33.
Sentence 1: While he got the ball with his tackle, he followed through with extreme force straight onto both of Sterling's legs, and referee Michael Oliver was sent to the monitor.
  Fact 1.0: A player got the ball with his tackle.
  Fact 1.1: That player followed through with extreme force straight onto both of Sterling's legs.
  Fact 1.2: Referee Michael Oliver was sent to the monitor.

Retrieved items:
<item 1>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 1>

<item 2>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:22 p.m.: Williams connects with Mario Williams right at the line of scrimmage to convert the third-and-4 at the USC 45.

8:21 p.m.: Jet sweep by Washington picks up 10 to the USC 35, following by a rush of six by Jones right up the middle. Trojans now have 47 yards on the ground
as they look to wake their offense up in the first half.

8:20 p.m.: USC will start its drive from its own 25.

8:16 p.m. Notre Dame scoring play: On a third-and-7, Hartman throws a short pass out to Mitchell Evans, who is stopped right away only for a gain of five. Notre
Dame is forced to settle for the 36-yard field goal, which Spencer Shrader successfully boots. Notre Dame 10, USC 3

8:14 p.m.
</item 2>

<item 3>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
7:03 p.m.: Before the start of Saturday's game, be sure to read about Caleb Williams' legendary high school game between DeMatha and Gonzaga in 2018, which
helped put him on the map.

How to watch USC vs. Notre Dame

Date: Saturday, Oct. 14

Saturday, Oct. 14 Time: 7:30 p.m. ET

7:30 p.m. ET Location: Notre Dame Stadium, South Bend, Ind.

Notre Dame Stadium, South Bend, Ind. TV channel: NBC

NBC Live stream: Peacock, Fubo

The latest edition of the rivalry between USC and Notre Dame will be carried on NBC. The game will begin at 7:30 p.m. ET from Notre Dame Stadium in South Bend,
Ind. on Saturday, Oct. 14.

There will be several options to stream the game. The game can be found on Peacock or on Fubo, which offers a free trial.
</item 3>

<item 4>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He picks up five yards on successive carries to bring up a third-and-5.

Third quarter

10:05 p.m.: Estime ends the third quarter with an impressive run to the left, hitting the hole and ultimately being brought down at the Notre Dame 21 by Zion
Branch after a gain of 14.

10:04 p.m.: False start backs USC up before the punt. The punt from Eddie Czaplicki is still a good one as it goes out of bounds at the Notre Dame 7 with eight
seconds left in the third quarter.

10:03 p.m.: Notre Dame lets Williams have the 10-yard completion to Jackson on a wide receiver screen, but it will still bring up a Trojan punt.

10:02 p.m.: Notre Dame's defensive line gets to Williams again, this time it's Rylie Mills and Nana Osafo-Mensah bringing Williams down for a loss of eight, and
USC is backed up all the way to a third-and-28.
</item 4>

<item 5>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:50 p.m.: This has been a half to forget for Williams. He again throws a pass into double coverage, and is again picked off, this time by Morrison.

There's just something special about 2️⃣0️⃣ in prime time 🤩#GoIrish☘️ pic.twitter.com/uzKZ40XseE — Notre Dame Football (@NDFootball) October 15, 2023

8:48 p.m.: Williams connects with Mario Williams for 10 yards and a first down after missing Washington on a deep ball to start the drive. He then has to throw
the ball away after he gets chased in the backfield by Bertrand.

8:43 p.m. Notre Dame scoring play: Estime makes 'em pay, plowing ahead for two yards and the touchdown to immediately cash the interception in to seven points.
Notre Dame 17, USC 3

8:42 p.m.
</item 5>

<item 6>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 6>

<item 7>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Ultimately, the Tottenham defender would escape without further punishment for one reason: he missed. Just like Kai Havertz of Arsenal earlier this weekend, who
also remained on the pitch against Newcastle for a similar incident, Udogie's tackle would not reach the necessary threshold for a straight red as he did not
make full contact with Sterling.

NBC commentator Jon Champion, who has real-time access to the VAR communication, said that the review ultimately determined the tackle was an "upper-level
yellow card" that didn't quite meet the qualifications for a red.

Cristian Romero next to avoid straight red card despite review

Just four minutes later, another Tottenham defender would again get away with just a booking despite a VAR review for a possible red card.

Cristian Romero, often criticised for his reckless nature, had a kick-out at Levi Colwill in the 22nd minute behind the play while laying on the ground. He
kicked Colwill right in the calf, but no action was taken.

This passage of play was not reviewed by VAR.
</item 7>

<item 8>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He tries to find Evans up the middle, but Christian Roland-Wallace swats the ball out of Evans' hands to force the three-and-out.

8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and
giving the Fighting Irish the ball at their own 33.

8:31 p.m.: Jones is stopped a yard short on the third-down run, and the Trojans again face a fourth-and-1. The offense stays out on the field.

8:30 p.m.: Branch shows off his explosiveness, blazing ahead for 17 yards to set up a much more manageable third-and-3 at the Fighting Irish 31.

8:28 p.m.: Following an incompletion, Williams appeared to score a 38-yard rushing touchdown to tie the game at 10.
</item 8>

<item 9>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Jones then rushes for three yards.

7:45 p.m.: Austin Jones picks up just five on the first-down carry, but on the second-down play, Notre Dame's Benjamin Morris is called for defensive holding on
a pass attempt, giving USC the first down up to the 34.

7:44 p.m.: Zachariah Branch returns the kickoff out to the USC 19.

7:39 p.m. Notre Dame scoring play: The Fighting Irish are on the board first. Sam Hartman drops back and fires a pass to a leaping Gi'Bran Payne, who
back-pedals into the end zone for the 4-yard touchdown. Notre Dame 7, USC 0

7:39 p.m.: Back-to-back runs by Audric Estime pick up eight yards to set up a third-and-2.

7:37 p.m.
</item 9>

<item 10>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 10>
=== END ITEM id=93e7eadaab052582 ===
