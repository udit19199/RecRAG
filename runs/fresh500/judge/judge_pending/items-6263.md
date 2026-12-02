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

This file has 1 items.

=== ITEM id=55f322325c36e7ed ===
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
</item 1>

<item 2>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Pros

The lines don’t usually move as fast as other bet types: Prop bet odds are developed based on game lines and totals at sportsbooks, but prop bet lines tend to
adjust more slowly. Let’s say you’re keeping an eye on the New York Jets vs. the Buffalo Bills, and you see the total shift due to an incoming winter storm.
While many bettors will scramble to get their bet in on the ‘under’ before the lines move too much, it’s a good idea to scope out the prop bets for individual
players. The main lines are shifting, but most of the best sports betting sites don’t have the personnel to keep tabs on every possible player, so you could
find value in an ‘under’ on a quarterback’s passing yards because the lines haven’t caught up yet.

Prop bet odds are developed based on game lines and totals at sportsbooks, but prop bet lines tend to adjust more slowly. Let’s say you’re keeping an eye on the
New York Jets vs.
</item 2>

<item 3>
Best sportsbook bonus offers for NFL Monday Night Football Eagles vs. Seahawks: Claim over $5,000 in bonuses from Bet365, BetMGM, BetRivers, Caesars Sportsbook,
DraftKings and FanDuel  (Sporting News, 2023-12-18T21:00:03+00:00)
Top Sportsbook Bonuses Offer Promo Code Caesars Sportsbook Get $1,000 First Bet on Caesars NEWS1000 BetMGM $1,500 First Bet SPORTSPICK Bet365 First Bet Safety
Net up to $1,000 --or-- Bet $5, Get $150 in bonus bets TSNCO FanDuel Bet $5 on any moneyline, Get $150 in bonus bets if your team wins Click to claim DraftKings
Up to $1,200 in welcome offers Click to claim BetRivers 2nd chance bet up to $500 SPORTSRIV

Claim $5,000+ in sports betting bonuses for Eagles vs.
</item 3>

<item 4>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
A winning lineup will likely feature a strong mix of stud fantasy contributors with 1x-1.6x boosts, as well as matchup-based sleepers with larger multipliers.
Each player is assigned a scoring multiplier based on their value as determined by SuperDraft. Users can roster any player in their lineup with no restrictions.

MORE: Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

Here are the most notable scoring rules for SuperDraft NFL contests: Half-point PPR, four-point passing TDs, two-point bonuses for 100 rushing yards, 100
receiving yards, and 300 passing yards.
</item 4>

<item 5>
NBA Prop Bets - Best Team and Player Props 2023/24 Season (Sporting News, 2023-10-02T23:49:35+00:00)
Pay attention to player and team news: Oddsmakers use various information to develop their lines for games and players, and you should, too. Keep tabs on player
news and injuries, when top players are being rested, how they performed in recent games, and more. You can find value in player and team props by gathering
information from multiple sources and tracking how players and their teammates perform. For example, if one of the starting guards is questionable for a game,
you might want to consider the other guard for increased points or assists since they’ll likely handle a heavier load.

Keep an eye on usage and minutes: Even slight increases to a player’s average minutes can make a difference when betting player props, especially later in the
season when aging veteran players tend to rest more. Keep yourself informed on usage and minutes trends for the players you’re considering betting on, and use
them to your advantage.
</item 5>

<item 6>
NBA Prop Bets - Best Team and Player Props 2023/24 Season (Sporting News, 2023-10-02T23:49:35+00:00)
Accept the terms and conditions: Before finalizing your account information, you must accept the sportsbook’s terms and conditions. We recommend you read
through these to understand the rules your sportsbook will enforce regarding bets, especially for the sports you intend to wager on. The terms and conditions
are also available on the sportsbook website for you to read at any point.

Get your bonus: At this point, you can accept your welcome bonus. Be sure to read through the bonus requirements before accepting anything. If a bonus code is
needed, which you can find on our website, this is where you will input it during the registration process.

Make a deposit: Now that you’ve signed up for an account, you can start funding your bankroll by making a deposit. Most legal sportsbooks have a variety of ways
you can add funds to your account, such as through your bank or an e-wallet.

Start betting: Go to the basketball section of your sportsbook and select the NBA.
</item 6>

<item 7>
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
</item 7>

<item 8>
NFL Best Bets Week 9: Colts clobber Panthers, Dolphins drop Chiefs in Germany (Sporting News, 2023-11-03T20:56:00+00:00)
The past few weeks of the 2023 NFL season have reminded us that no matter how smooth you sail to start the voyage, choppy waters will surely come at some point.
We started the first six weeks with a best bets winning percentage of well over .700, but we have come crashing back down to Earth over the past two weeks. We
love our Week 9 best bets, though, and we're confident that we can all get back on track and make you some cash.

Every Friday afternoon, we unveil my favorite moneyline, spread, over/under, and player prop wagers for the upcoming weekend. We run the gauntlet and handpick
the best value opportunities on Caesars and SuperDraft, then tell you exactly how and why you should attack the books to make some money. And through eight
weeks, despite some bumps in the road, we have made plenty of money.
</item 8>

<item 9>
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
</item 9>

<item 10>
FanDuel Picks Week 15: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-13T20:28:00+00:00)
The best part of fantasy football is watching the team you draft go out there and have a chance to win a championship, forever cementing your bragging rights
over your friends for years to come. The worst part of fantasy is watching the team you drafted go out there and get injured, forget how to play the sport, and
then plummet to the bottom of the standings. So if you were one of the lucky ones to reach postseason football in the fantasy world -- congratulations. If you
weren't, good news -- just because the regular season has come to a close doesn't mean we can't still keep searching for ways to win. That's why we're heading
over to FanDuel to craft the perfect Week 15 DFS lineup to give us something to root for all day long while our friends stress about their team faltering
despite dominating for 14 weeks.

Before we break down our picks and strategy, here are the most notable scoring rules for FanDuel contests: four-point passing TDs and half-point PPR.
</item 10>

<item 11>
Best sportsbook bonus offers for NFL Monday Night Football Eagles vs. Seahawks: Claim over $5,000 in bonuses from Bet365, BetMGM, BetRivers, Caesars Sportsbook,
DraftKings and FanDuel  (Sporting News, 2023-12-18T21:00:03+00:00)
Monday Night Football closes out the NFL’s Week 15 tonight with a pair of teams desperately looking to snap losing streaks. The Eagles vs. Seahawks matchup
should be an exciting game, making it a great time to use our sportsbook bonus codes and links to sign up for new sports betting accounts and claim some
fantastic welcome offers.

Before tonight’s MNF kickoff in Seattle, just use our exclusive bonus codes at Bet365, BetMGM, BetRivers, Caesars Sportsbook, DraftKings and FanDuel to claim
more than $5,000 in bonuses.
</item 11>

<item 12>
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
</item 12>

<item 13>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
The season of giving is here as we wind down the 2023 NFL season. We've already given you winners and losers, highs and lows, sleepers and busts, and a few
moments to forget, but we hope to keep giving you more of the positives to look back on as the season enters its final weeks. If you need to scratch that
fantasy itch with your season-long league coming to an end, look no further than our FanDuel DFS lineup for Week 14, which will ideally provide us with enough
cash to boost the economy this holiday season.

Before we break down our picks and strategy, here are the most notable scoring rules for FanDuel contests: four-point passing TDs and half-point PPR.
</item 13>

<item 14>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Let’s say you’re keeping an eye on the New York Jets vs. the Buffalo Bills, and you see the total shift due to an incoming winter storm. While many bettors will
scramble to get their bet in on the ‘under’ before the lines move too much, it’s a good idea to scope out the prop bets for individual players. The main lines
are shifting, but most of the best sports betting sites don’t have the personnel to keep tabs on every possible player, so you could find value in an ‘under’ on
a quarterback’s passing yards because the lines haven’t caught up yet. There’s greater variety: The three main bet types—moneylines, point spreads, and
totals—are constant in every major sport, but they don’t offer a lot in the way of variety. Prop bets do. They can add interest to a game that may seem
one-sided in the major markets. Larger sporting events, especially the Super Bowl, offer a massive variety of bets, ranging from the typical to the exotic and
everything in between.
</item 14>

<item 15>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
Here are our favorite sportsbooks for NBA betting.

DraftKings Sportsbook for NBA betting

DraftKings is one of the most recognizable names in online sports betting, notably for its frequent promos to enhance NBA odds. The platform boasts a diverse
range of prop bets tailored to the most prominent NBA players and provides a seamless live NBA betting experience through its app.

For newcomers, DraftKings has a lucrative offer. Upon joining, there's no need for a special code to take advantage of a promo with a total promotional value of
up to $1,200.

In the past, DraftKings has run special promotions tailored to NBA enthusiasts. One such offer allowed customers to earn $200 in bonus bets simply by placing a
$5 bet on any NBA Finals game. This highlights the company's commitment to delivering value for its dedicated betting community.

FanDuel Sportsbook for NBA betting

FanDuel is another name that resonates strongly within the NBA betting community, garnering popularity and success akin to its counterpart, DraftKings.
</item 15>

<item 16>
NBA Prop Bets - Best Team and Player Props 2023/24 Season (Sporting News, 2023-10-02T23:49:35+00:00)
Remember that some of the best players in the NBA were once on the bench for most games until small increases in their playing time gave them a chance to shine.

Shop for the best lines: This tip applies to every bet you make. Using multiple sportsbook accounts lets you find the best odds for every NBA prop bet. Even the
smallest differences, like one sportsbook having odds at +125 and another at +135, can make a difference in your profit. By shopping for the best lines, you can
make smarter bets and find the best value.

Related Pages:
</item 16>

<item 17>
FanDuel Picks Week 15: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-13T20:28:00+00:00)
For those unfamiliar, SuperDraft's DFS scoring involves point multipliers as opposed to traditional salary-capped or tiered contests. A winning lineup will
likely feature a strong mix of stud fantasy contributors with 1x-1.6x boosts, as well as matchup-based sleepers with larger multipliers. Each player is assigned
a scoring multiplier based on their value as determined by SuperDraft. Users can roster any player in their lineup with no restrictions.

MORE: Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

Here are the most notable scoring rules for SuperDraft NFL contests: Half-point PPR, four-point passing TDs, two-point bonuses for 100 rushing yards, 100
receiving yards, and 300 passing yards.
</item 17>

<item 18>
2023 Kentucky online sports betting sites: Best legal sportsbooks, promos, bonuses, mobile apps, how to bet (CBSSports.com, 2023-10-13T21:17:17+00:00)
2. DraftKings Sportsbook: DraftKings offers a variety of betting markets and its rewards program caters especially to those who are daily fantasy sports
players. Rewards points are earned for most wagers and can be redeemed for free bets, merchandise, or DFS entries in any sport DraftKings offers. New customers
can bet $5 and receive $200 in free bets with their current promotion. The sportsbook is also known for its frequent and generous profit boosts that customers
can used on specific bet types, including Same Game Parlays.

3. FanDuel Sportsbook: FanDuel offers a complex wagering menu similar to its chief competitor, DraftKings. Live betting markets and SGPs are often enhanced with
specific profit boosts on the site and the interface is one of the cleanest and easiest to use among the offerings. Unlike its competitors though, FanDuel does
not offer a rewards program for its customers at this time.



4.
</item 18>

<item 19>
Best sportsbook bonus offers for NFL Monday Night Football Eagles vs. Seahawks: Claim over $5,000 in bonuses from Bet365, BetMGM, BetRivers, Caesars Sportsbook,
DraftKings and FanDuel  (Sporting News, 2023-12-18T21:00:03+00:00)
To claim the maximum 20% deposit match of $1,000 you will need to deposit $5,000. There is also a 25x playthrough requirement to claim the full amount.

FanDuel promo code link for MNF Eagles vs. Seahawks: Bet $5 on any moneyline, get $150 in bonus bets if your team wins

FanDuel is giving new customers who use our exclusive FanDuel promo code link a chance to claim $150 in bonus bets.

All you have to do is use our FanDuel promo code link to sign up for a new account. Then bet at least $5 on any moneyline and, on top of your winnings, you’ll
get $150 in bonus bets if your team wins.
</item 19>

<item 20>
FanDuel Picks Week 14: Best NFL DFS lineup advice for daily fantasy football tournaments (Sporting News, 2023-12-07T22:17:00+00:00)
DEF New Orleans Saints vs. Panthers ($4,300). The Panthers are and have been a complete disaster this year, only shielded by the fact that they play in
Charlotte rather than the Boston and New York areas. They have a QB who can't compete with the extreme lack of talent up and down the roster, a lame-duck
coaching staff, and countless other factors. They're 1-11 and are playing a divisional rival that, despite being 5-7, is somehow not out of the playoff race.
New Orleans' offense is a mess, but the defense should be primed to bounce back after a rough Week 13.

Best SuperDraft NFL DFS Picks for Week 14

This year, we're also listing our favorite DFS plays on SuperDraft.

For those unfamiliar, SuperDraft's DFS scoring involves point multipliers as opposed to traditional salary-capped or tiered contests.
</item 20>
=== END ITEM id=55f322325c36e7ed ===
