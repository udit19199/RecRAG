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

This file has 4 items.

=== ITEM id=e1b70702c03bd272 ===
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
The 2023 guide reviews MLB sportsbooks including DraftKings, FanDuel, BetMGM, Caesars, Bet365 and BetRivers, highlighting game and player props, futures, live
betting, promotions and rewards. Apps support pregame/in-game wagers and odds tracking, but bets require being within a state where online sports betting is
legal. Common wagers include moneylines, 1.5-run spreads, totals, First 5 Innings, props and futures.
</item 1>

<item 2>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
Wilson has turned into "Checkdown Charlie" as a result of conservative coaching, and we don't expect that to change in the early going. Lean into the narrative
and sprinkle a little cash on Kelce to break the plane first.

Our pick: Bet on it

FriENDZONE: Travis Kelce to NOT score a TD (+120)

Obviously, based on our last recommendation, we're friendzoning this bet and not laying down any action on it.

Our pick: Pass

Running Away Together: Chiefs to have 150+ Total Rushing Yards (+420)

The strength of the Jets roster is along the defensive line, and the Chiefs are a pass-first team that loves to light it up through the air. This is the first
time that Patrick Mahomes is playing in the New York area. He'll want to put on a show, and Andy Reid certainly isn't going to hold him back.
</item 2>

<item 3>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Let’s say you’re keeping an eye on the New York Jets vs. the Buffalo Bills, and you see the total shift due to an incoming winter storm. While many bettors will
scramble to get their bet in on the ‘under’ before the lines move too much, it’s a good idea to scope out the prop bets for individual players. The main lines
are shifting, but most of the best sports betting sites don’t have the personnel to keep tabs on every possible player, so you could find value in an ‘under’ on
a quarterback’s passing yards because the lines haven’t caught up yet. There’s greater variety: The three main bet types—moneylines, point spreads, and
totals—are constant in every major sport, but they don’t offer a lot in the way of variety. Prop bets do. They can add interest to a game that may seem
one-sided in the major markets. Larger sporting events, especially the Super Bowl, offer a massive variety of bets, ranging from the typical to the exotic and
everything in between.
</item 3>

<item 4>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
Travis Kelce has been catching a lot more than footballs lately, and fans everywhere have been swift to hop on the Taylor Swift bandwagon. The celebrity couple
has been in the news for well over a week now, and despite the fatigue from many -- Chris 'Mad Dog' Russo's rant being among the most vocal -- companies like
FanDuel just can't help but lean into a profitable storyline. Are they for real or is this "Love Story" just some extravagant publicity stunt?

Time will tell, but one thing's for certain when it comes to the media, social media, newspapers, football fans, Swifties, and just about everyone else within
the 50 states and U.S. territories, including Puerto Rico and Guam: "You need to calm down." Regardless, Kelce and Swift take their tour on the road to
Broadway, a place that puts on all the great shows.
</item 4>

<item 5>
Sporting News published FanDuel NFL DFS lineup-advice articles for Weeks 14 (Dec. 7, 2023) and 15 (Dec. 13). Both offer tournament picks for fans seeking
daily-fantasy action as the season-long fantasy season winds down; the Week 15 piece specifically targets those who missed the playoffs. FanDuel scoring
includes four points per passing touchdown and half-point PPR.
</item 5>

<item 6>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
But if that player is involved in the game even for a single play, then the bet stands.

We recommend reading through the T&Cs before placing any wagers so you’re not caught by surprise if an unexpected event should happen.

Related Pages:
</item 6>

<item 7>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
To Travis and Taylor, "Welcome to New York." It's been waiting for you. Well, actually, the swamps of northern New Jersey have. Enjoy the traffic and a look at
the famous skyline.

For bettors, where there is hype, there's also an opportunity to make some money. FanDuel has released a special prop bets menu, cleverly called "Prop Stars"
for the Swift-inspired wagers. Here's a look at how you can catch some cash in prime time.

MORE: Jets vs. Chiefs betting preview

FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4

Top of the Charts: Travis Kelce to have the Most Receiving Yards in the Game (+140)

The Jets know that Kelce is trouble long before he even walks in. If they want any chance in this game, they'll have to slow down No. 87.
</item 7>

<item 8>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
Bettors would be in the green, and those wearing green would be the ones with red-ish, cartoon-like faces. Odds are, Wilson would have to be atrocious again
considering New York's defense isn't a pushover. The Jets often like to make games close, even when they seemingly have no business in doing so. Even if they
are steamrolled, a garbage time score is more than enough to ruin this wager.

Our pick: Pass

Opening Act: Travis Kelce First TD Scorer (+400)

Out of all the specials, this one is our favorite. The Chiefs will likely score first whether they get the opening kickoff or not. When we look at the Jets, we
see an offensive coordinator that somehow underrated Micah Parsons and a team that refuses to take the training wheels off their former gunslinging quarterback.
</item 8>

<item 9>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
87. This is a New York defense that's been very good, although not quite great, over the last year and continues to improve. Robert Saleh's troops have held
opponents in check, giving their anemic offense a fighting chance most weeks, but if there's one thing that Gang Green struggles to defend against, it's the
tight end. They're giving up the fifth-most receiving yards to the position this season (56.3) and just allowed Pharoah Brown to beat them for a long 58-yard
touchdown last Sunday. Getting +140 is a nice price for the best pass-catcher in this game, but there's too much blowout potential to warrant taking a flier
here.

Our pick: Pass

Seeing Red: Chiefs to Win by 22+ (+380)

If this bet ends up cashing, the "Seeing Red" tagline would apply to a lot more than just Chiefs fans.
</item 9>

<item 10>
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
</item 10>

<item 11>
The 2023 guides compare DraftKings, FanDuel, BetMGM, Caesars, bet365, BetRivers and others across MLB, NBA and golf. Bets include spreads, moneylines, totals,
props, parlays, futures and live wagers; odds and promotions vary by operator and state. Vermont planned online betting for January 2024, with five applicants
and launches scheduled for Jan. 11. Offers included bonus bets and deposit matches, often with expiry
</item 11>

<item 12>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
But Wilson doesn't have time to be the anti-hero, or villain, as traditionalists would say. He needs to flip the script and shake it off. The Jets need to let
him sling the ball around the field instead of worrying about the bad turnovers. They aren't winning this game 14-10, and they aren't winning anything if they
can't let their quarterback be who he is. Are we betting this? Absolutely not, but that would be one heck of a plot twist, right? Perhaps the script writers are
working overtime.

Our pick: Pass

Platinum Performance: Travis Kelce to Score 3+ TDs (+2500)

When it comes to Kelce's greatest hits, he prefers to save them for division rivals like the Raiders and Chargers. In your wildest dreams this bet might hit,
and it might happen in reality too.
</item 12>

<item 13>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
It's not glamorous, but they'll score again. Shutting out NFL teams is no easy task, but the Chiefs defense is much improved and the Jets look like a team that
doesn’t have a quarterback. Don’t consider it likely to hit, but +3400 wagers hardly ever are. Consider this a fun bet, unless you’re a Jets fan, and see how
long K.C. can keep NYC off the scoreboard. They might just do it for the entire game.

Our pick: Bet on it (with a small wager)
</item 13>

<item 14>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Pros

The lines don’t usually move as fast as other bet types: Prop bet odds are developed based on game lines and totals at sportsbooks, but prop bet lines tend to
adjust more slowly. Let’s say you’re keeping an eye on the New York Jets vs. the Buffalo Bills, and you see the total shift due to an incoming winter storm.
While many bettors will scramble to get their bet in on the ‘under’ before the lines move too much, it’s a good idea to scope out the prop bets for individual
players. The main lines are shifting, but most of the best sports betting sites don’t have the personnel to keep tabs on every possible player, so you could
find value in an ‘under’ on a quarterback’s passing yards because the lines haven’t caught up yet.

Prop bet odds are developed based on game lines and totals at sportsbooks, but prop bet lines tend to adjust more slowly. Let’s say you’re keeping an eye on the
New York Jets vs.
</item 14>

<item 15>
NBA Prop Bets - Best Team and Player Props 2023/24 Season (Sporting News, 2023-10-02T23:49:35+00:00)
Pay attention to player and team news: Oddsmakers use various information to develop their lines for games and players, and you should, too. Keep tabs on player
news and injuries, when top players are being rested, how they performed in recent games, and more. You can find value in player and team props by gathering
information from multiple sources and tracking how players and their teammates perform. For example, if one of the starting guards is questionable for a game,
you might want to consider the other guard for increased points or assists since they’ll likely handle a heavier load.

Keep an eye on usage and minutes: Even slight increases to a player’s average minutes can make a difference when betting player props, especially later in the
season when aging veteran players tend to rest more. Keep yourself informed on usage and minutes trends for the players you’re considering betting on, and use
them to your advantage.
</item 15>

<item 16>
Best Golf Betting Sites and Apps - Top Sportsbooks for Golf 2023 (Sporting News, 2023-10-13T21:38:36+00:00)
DraftKings also allows live betting on individual holes and shots during the tournament. FanDuel Sportsbook: FanDuel is another great app for golf betting,
offering a wide range of markets and props for PGA Tour events and major championships. Some of its golf odds and props include top-20 finishes, head-to-head
matchups, and first-round leaders. It also covers international golf events such as the DP World Tour and the Ryder Cup. BetMGM Sportsbook: BetMGM is a reliable
app for golf betting, providing various markets and props for PGA Tour events and major championships. Its offerings include event winners, top finishers, and
hole-in-one props. Like DraftKings and FanDuel, BetMGM offers live betting options for golf. Caesars Sportsbook: Caesars is a well-known company in the sports
betting world and offers a user-friendly platform for golf betting.
</item 16>

<item 17>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
And please, have fun and bet responsibly.

Our pick: Bet on it (with a small wager)

Exes & 0s: NY Jets to Score 0 Total Points (+3400)

The Jets are currently back in a familiar place as the laughingstock of the NFL. Swift, like many celebrities, has plenty of exes, but she always scores again.
Maybe the haters are right. Maybe Kelce will be the subject of the next big hit. Maybe the publicists are cashing checks with this brilliant idea. Maybe it's
real. Time will tell, but when the relationship inevitably falls apart like most dream celebrity couples do, there is always another someone. Point is, the Jets
are without the quarterback they married, and now they're back together with Wilson. It's not glamorous, but they'll score again.
</item 17>

<item 18>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
Don't expect the Chiefs to start running until it's time to chew the clock.

Our pick: Pass

Seemingly Ranch: Travis Kelce Last TD Scorer (+550)

Ranch is a fine condiment and beloved by many, which makes this wager something that should be seen as an insult to ranch fans everywhere. Unless the Jets make
this a close game or send it to overtime, we have a hard time believing that Kelce will even be on the field to score the last touchdown. Avoid this one like
people with taste buds avoid bleu cheese and treat your nuggets with respect.

Our pick: Pass

Plot Twist: Zach Wilson to have 300+ Passing Yards (+1800)

If you asked the average Jets' fan what is holding this roster back, the overwhelming results would be Wilson. "I'm the problem, it's me," would probably
qualify as the lyrics played in his walk-up song if fans had anything to say about it.
</item 18>

<item 19>
Sporting News reviewed FanDuel’s Taylor Swift-themed “Prop Stars” bets for Chiefs-Jets Week 4, amid the publicity around Swift and Travis Kelce. Picks: bet
Kelce as first TD scorer (+400); make small wagers on Kelce scoring 3+ TDs (+2500) and the Jets being shut out (+3400). Pass on Kelce leading receiving yards
(+140), Chiefs winning by 22+ (+380), Kelce not scoring (+120) or
</item 19>

<item 20>
FanDuel 'Prop Stars' Picks: Best bets for Travis Kelce & Taylor Swift-inspired props for Chiefs-Jets Week 4 (Sporting News, 2023-09-28T21:41:00+00:00)
In your wildest dreams this bet might hit, and it might happen in reality too. Kelce could be schmoozing in the suite when the second half begins rather than
throwing blocks and catching footballs on the field. But if the Jets keep it close, they are prone to being exploited by players like Kelce. With receivers
lacking on the Chiefs sideline, the tight end might put on a show that is typically only found in show business. Considering he hosted “Saturday Night Live”
back in March, Kelce is familiar with how to tell a story. We have him scoring once, so what’s another two times to cash a monster long shot? Don't count on it,
but don't rule it out either. And please, have fun and bet responsibly.
</item 20>
=== END ITEM id=e1b70702c03bd272 ===

=== ITEM id=843b2f0b0e2b0ec3 ===
Gold sentences and facts:
Sentence 0: The co-CEO arrangement would free Petersen up to do what he loved – "getting beers with customers," in the words of two former Flexport employees.
  Fact 0.0: The co-CEO arrangement would free Petersen up to do what he loved
  Fact 0.1: Petersen loved 'getting beers with customers'
  Fact 0.2: The phrase 'getting beers with customers' is from the words of two former Flexport employees
Sentence 1: Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.
  Fact 1.0: Petersen has spent the past month cutting costs
  Fact 1.1: Petersen's cost cutting includes laying off about 20% of Flexport's workers
  Fact 1.2: The layoff is about 600 people
Sentence 2: Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board, calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
  Fact 2.0: Dave Clark is a former Amazon executive
  Fact 2.1: Dave Clark was ousted as CEO of Flexport just a year into the job
  Fact 2.2: Dave Clark fired back at Flexport's founder and board
  Fact 2.3: Dave Clark called recent reporting on Flexport 'deeply concerning'
  Fact 2.4: Dave Clark made the comments Monday
  Fact 2.5: Dave Clark made the comments in a lengthy post on social media site X
  Fact 2.6: The comments followed a CNBC report
  Fact 2.7: The CNBC report provided new information about Dave Clark's last days at Flexport
  Fact 2.8: Flexport is a freight forwarding and customs brokerage startup
  Fact 2.9: Flexport is valued at $8 billion

Retrieved items:
<item 1>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Many of his allies at Amazon who joined him at Flexport were summarily fired by Petersen shortly after his departure. On Sept. 13, Flexport's chief legal
counsel, Chris Ferro, contacted Clark. Ferro told him that his resignation a week prior had not been accepted, according to a person familiar with the
conversation. Instead, Ferro told Clark that Flexport's board met the day after Clark resigned and voted to fire him for cause, the person familiar said. Ferro
said the board minutes didn't yet reflect why Clark had been fired, the person said. Ferro allegedly told Clark that Flexport would be willing to give him a
block of 2 million shares — worth millions of dollars — if he signed a separation agreement that included nondisclosure and nondisparagement clauses. Clark
declined, the person said. Shortly after Flexport reached out with the offer, Clark took the stage at the same supply chain conference in Phoenix that Petersen
spoke at earlier in the day.
</item 1>

<item 2>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
The mixed messaging from the 43-year-old Flexport founder underscores the dysfunction surrounding the sudden firing of Clark, who previously spent 23 years at
Amazon and built its mammoth logistics network on the way to becoming one of Jeff Bezos' top deputies. It's also indicative of a bigger challenge facing
Flexport, whose software is designed to simplify the process of transporting goods. The company was valued at $8 billion by private investors in early 2022,
just as the economy was turning and the 10-year tech bull market was coming to an end. As a high-valued company backed by powerful VCs, Flexport has been trying
to simultaneously operate in Silicon Valley startup growth mode while also restraining expenses to reflect the new economic realities and to cope with supply
chain bottlenecks. This account is based on conversations with people close to Clark and Petersen. They requested anonymity to discuss confidential
interactions. Their perspectives have been corroborated by internal documents and communications reviewed by CNBC.
</item 2>

<item 3>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
He didn't hold back. "The only thing I really regret from the past year was I sort of picked the wrong founder," Clark said. "Basically, it was a place of
extending my reputational halo to a group that, in my opinion, didn't deserve it. Largely, because about half the team was let go last week on Friday, the most
brutal nonseverance packages I've ever seen in my life. It was about as disrespectful a way as humanly possible."

Amazon showdown

On top of the public relations fallout from the Clark saga and any legal wrangling that may follow, Flexport faces staffing turnover and a growing threat from
Clark's former employer. Flexport recently ousted Wagers as CFO and lost its human resources chief. More layoffs are expected soon, sources said, after the
company cut 20% of its staff in January. On Sept.
</item 3>

<item 4>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
In this article SHOP-CA

UPS

FDX

AMZN Follow your favorite stocks CREATE FREE ACCOUNT

Dave Clark (L) and Ryan Petersen (R) Getty Images

On Sept. 13, Flexport founder Ryan Petersen took the stage at North America's premier supply chain conference in Phoenix. It was exactly a week after he'd
forced out his hand-picked successor as CEO, ex-Amazon executive Dave Clark, so Petersen could once again run the show. Sitting in the first few rows of
attendees was Clark, the man he'd ousted just a year into the job. Petersen was surprised that he showed up, according to people with knowledge of the matter.
Days earlier, Petersen had excoriated Clark, alleging he'd secretly expanded the company's headcount and taken on unnecessary leases without Petersen or the
board's knowledge. On X, formerly known as Twitter, Petersen wrote, "Strategic Plan, Day 1: Make better decisions!"
</item 4>

<item 5>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Five hours after the letter was sent, the source close to Petersen contacted CNBC and asked to retract their statements and all details related to Clark's
firing or about the so-called whistleblower. CNBC declined to retract his statements. Petersen has since deleted several of his posts criticizing Clark.

Dave Clark, Amazon's former senior vice president of worldwide operations. Lindsey Wasson | Reuters

The letter cited two documents that had been presented to the board. Both were viewed by CNBC. The first was a pre-acquisition financial analysis of the
Deliverr deal, and the second was a review of Flexport's first-quarter numbers. The Deliverr analysis was presented by the co-CEOs to the board for their
approval and was shaped by multiple prior board meetings. Clark's camp suggested that other factors may have led to the abrupt firing. For example, politics.
</item 5>

<item 6>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
By late 2022, prices of ocean freight from Asia to the U.S. West Coast were down 90% from a year earlier, due largely to weakening global demand. Because
Flexport makes money by charging fees for the transportation of goods, the company's business was getting hammered. But Wagers and Stuart Leung, a Flexport
finance executive and a close Petersen ally, were reluctant to pare back forecasts, frustrating Clark, who felt those projections were overly optimistic. Wagers
and Leung did not respond to CNBC's interview requests. Clark ultimately prevailed, but the revised forecasts distressed Petersen. Clark, Petersen and Wagers
met in Texas in mid-August to fine-tune the forecasts. A source close to Petersen told CNBC that the meeting went poorly for Clark because a so-called
whistleblower — identified as a senior finance executive — stepped forward shortly before it began and told Petersen that the numbers being presented were "not
real."
</item 6>

<item 7>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
An attendee asked Petersen whether Flexport would ever get into last-mile logistics. Petersen paused, glanced at his watch, and said to keep an eye on the
morning news, according to a Flexport employee who witnessed the exchange and by a person who was told independently. The comment alarmed Clark and Flexport
executives, who were concerned that Petersen had disclosed material nonpublic information about a publicly traded company, according to people familiar with the
matter. Petersen didn't respond to calls or messages from CNBC, and the company declined to make him available for an interview. A Flexport spokesperson didn't
respond to CNBC's question about whether Petersen was aware of concerns about his statement at the event.

The 'whistleblower'

Clark's first quarterly board meeting as sole CEO was June 1. His second was Aug. 31, days before he was forced out. The board was made up largely of investors
who were betting on the founder.
</item 7>

<item 8>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
A Flexport spokesperson rejected that characterization. "Ryan Petersen returned as CEO in order to restore Flexport's culture of customer engagement, and drive
the growth and cost discipline required to return the company to profitability," the spokesperson said in a statement.

Get IPO ready

Clark arrived last year as the perfect hire for a tech startup trying to disrupt the age-old logistics industry. He'd built Amazon's logistics unit into a
juggernaut that rivaled carriers like UPS and FedEx .

Ryan Petersen, chief executive officer of Flexport, participates in a panel discussion during the Milken Institute Global Conference in Beverly Hills,
California, U.S., on Wednesday, May 4, 2022. Bloomberg | Bloomberg | Getty Images

Since 2021, Petersen had been seeking a successor for Flexport's then-operating chief, Sanne Manders, in part to address what several ex-employees described as
lingering issues with the company's troubled billing processes. Fixing that was Clark's job.
</item 8>

<item 9>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
For example, politics. Days after Clark was ousted, Petersen sent him a message — seen by CNBC — blasting one of his key female executives for wasting her days
at the company on "far left-wing political activism." The executive is a registered Republican. Stephens, the Founders Fund partner, also shared his contempt
for that executive weeks before Clark's departure, a person familiar with the board told CNBC. Stephens did not respond to CNBC's request for comment. Petersen
is also a venture partner at Founders Fund, the firm started by Peter Thiel, who was a prominent supporter of President Trump's 2016 campaign and more recently
bankrolled Senate candidates in Ohio and Arizona. Many of Thiel's closest confidantes at Founders Fund and elsewhere in the venture industry are outspoken
conservatives. Petersen's sole public political contribution in 2023 was to a Democratic political action committee associated with Sen. Joe Manchin of West
Virginia.
</item 9>

<item 10>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Their perspectives have been corroborated by internal documents and communications reviewed by CNBC. Petersen has publicly said Clark overspent, overhired and
overpromised, something his allies echoed to CNBC. He burned through cash and kept Petersen in the dark about key financials and an ambitious expansion into
providing end-to-end supply chain tools for small and medium-sized businesses. People close to Petersen pointed to a number of previously unreported incidents
that eroded his confidence in Clark. But documents viewed by CNBC and sources close to Clark undermine those claims. They show that Clark, who arrived when the
company was struggling to bill customers and track containers, worked closely with the board and Petersen to implement decisions that Flexport now suggests were
ill-advised. Evidence to support Flexport's claims of financial mismanagement is lacking, raising questions about whether that narrative was put forward to
justify Clark's exit. A Flexport spokesperson rejected that characterization.
</item 10>
=== END ITEM id=843b2f0b0e2b0ec3 ===

=== ITEM id=5f4ef9e733d19710 ===
Gold sentences and facts:
Sentence 0: Bankman-Fried was even compared to Warren Buffet and many called him the white horse of crypto (TechCrunch never did, for what it’s worth).
  Fact 0.0: Bankman-Fried was compared to Warren Buffet.
  Fact 0.1: Many people called Bankman-Fried the white horse of crypto.
  Fact 0.2: TechCrunch never called Bankman-Fried the white horse of crypto.
Sentence 1: Because FTX had grown so much, he could no longer run both companies, he said.
  Fact 1.0: FTX had grown so much.
  Fact 1.1: Bankman-Fried could no longer run both companies because FTX had grown so much.
  Fact 1.2: Bankman-Fried said this.
Sentence 2: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 2.0: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence.
  Fact 2.1: The defense countered that the FTX founder acted in good faith.
  Fact 2.2: The defense said the FTX founder never meant to commit fraud or steal.
  Fact 2.3: The defense said the FTX founder basically got in over his head.

Retrieved items:
<item 1>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
If it seems like his peer group supported him, or worse, fawned over him, that’s a real problem for the industry’s reputation.”

After FTX declared bankruptcy, Bankman-Fried went on an extensive media tour, doing interviews with The New York Times’ Andrew Ross Sorkin and Good Morning
America. Even under house arrest, he did interviews, including with The New Yorker. Bankman-Fried seemed to think that if he just explained things, everyone
would understand that what he did was a mistake, not a crime.
</item 1>

<item 2>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
The general sense I got, from the testimony of Bankman-Fried’s former friends, was that things just kept escalating

During Yedidia’s testimony, we were shown a photograph in court: former President Bill Clinton and former Prime Minister Tony Blair onstage in suits next to
Bankman-Fried, in a rumpled T-shirt and cargo shorts. Sure, dressing down is a staple of Silicon Valley startup culture — and a sign of its swagger. The defense
counsel tried to elicit testimony from Yedidia that the cargo shorts were evidence of Bankman-Fried’s humility, but the photograph seemed to signify just the
opposite: that the man in cargo shorts is so important, he doesn’t need to dress up, even to meet former world leaders.

Now, in court, Bankman-Fried is wearing a suit.

In 2019, just months after FTX was founded, Wang oversaw code called “allow_negative” that let Alameda Research avoid being liquidated by FTX’s risk management.
It was turned on in July.
</item 2>

<item 3>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Who is Sam Bankman-Fried, the former CEO of crypto exchange FTX? Is he a liar and a fraud? Or did he act in good faith, and like many a startup founder, fly too
close to the sun?

That answer ultimately lies with the jury, which was selected on Wednesday morning before lawyers for the government and then Bankman-Fried swapped two very
different stories of the former crypto mogul’s sudden rise and almost instantaneous fall.

Here’s what happened on the second day of the trial, which featured pointed allegations, a friend from MIT, and an audience replete with big names, including
Bankman-Fried’s professorial parents and Damian Williams, U.S. attorney for the Southern District of New York.

A conscious criminal…

The prosecution’s account of the alleged crimes by Bankman-Fried, who spent most of his day in court staring into a laptop while seated between his two
attorneys, featured a study in contrasts.
</item 3>

<item 4>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
The testimony set up an argument for the prosecution to bring in those tapes. The judge ruled in favor of the jury hearing the recordings and we briefly
recessed.

That was when Bankman-Fried’s mother approached the defense lawyers.

The late afternoon was short and snappy. Christian Drappi, a former Alameda software engineer who looked like a handsome funeral director in a black suit and
tie, testified briefly to set up the tape. When Changpeng Zhao, the CEO of Binance, announced on Twitter that he intended to acquire FTX, Ellison confessed the
theft of customer funds to him and a few other employees, Drappi said. The all-hands took place the following day, and was secretly recorded by an employee
who’d joined Alameda three days before.

In the recording, Ellison did indeed confess to stealing customer funds with Bankman-Fried’s approval. Drappi said he resigned less than 24 hours after the
meeting. The recording was later sent to Drappi, who sent it to the government.
</item 4>

<item 5>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
In the indictment, the prosecutors allege that Bankman-Fried lied to FTX investors. Some of those investors may be called on to testify, which is not the kind
of thing VC big shots generally enjoy — and which might create collateral damage for the industry.

If, for instance, Sequoia Capital did due diligence around its investment in FTX, whatever Bankman-Fried told its partners could be important. Was FTX already
sending Alameda customer funds at that point? Did Bankman-Fried know about it? And did he tell VCs at the time? (If he told them it wasn’t happening, that would
establish intent.) Binance was also an early investor in FTX, and former executives may be called on to testify as well, says Hermine Wong, the former head of
policy at Coinbase and a former SEC regulator.

Bankman-Fried’s defense can also introduce risks for people who dealt with him. Defense lawyers have several simultaneous objectives. First and foremost,
they’re trying to prove their client is not guilty.
</item 5>

<item 6>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
The recording was later sent to Drappi, who sent it to the government. Joseph Bankman, the defendant’s father and a senior advisor to FTX’s philanthropic arm,
wasn’t in the room for the recording. Barbara Fried looked unhappy, rubbing her left temple as though she had a tremendous headache.

And in a small miracle of pacing, the government got Zac Prince, the founder and former CEO of crypto lender BlockFi, on the stand just long enough to blame
FTX’s bankruptcy for BlockFi’s subsequent bankruptcy before we broke for the day.

I’ve been asked by some people why the reporting coming out of the trial seems so skewed toward the prosecution. There’s an answer for this: the prosecution has
put together a strong, comprehensive indictment of Bankman-Fried’s behavior at FTX and Alameda. The defense, so far, has managed to do almost nothing in
response.
</item 6>

<item 7>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Bankman-Fried is accused of using “billions of dollars in misappropriated FTX customer deposits” to help buy more than $200 million of real estate for himself,
make billions of dollars of investments for his own interest, and repay Alameda’s lenders, according to the indictment, Additionally, Bankman-Fried allegedly
used more than $100 million of customer funds to make political contributions; prosecutors can show evidence of those contributions in this trial, even though
they aren’t part of the charges brought. A second trial is scheduled for March 2024, with additional charges.

Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto — the trustworthy face of a sometimes-shady industry. He was also very interested
in publicity, sitting for many interviews both before and after the fall of FTX. The quick rise of FTX as an industry force was at least in part due to
Bankman-Fried’s appetite for attention.
</item 7>

<item 8>
SBF’s trial starts soon, but how did he — and FTX — get here? (TechCrunch, 2023-10-01T14:00:29+00:00)
He could face up to 115 years in jail if convicted on all charges.

The crypto industry as a whole suffered from FTX’s collapse, which was the first of many. BlockFi filed for Chapter 11 in November 2022, as did Genesis Global
Trading in January.

Where we are today

Bankman-Fried will be represented by Cohen & Gresser, and Mark Cohen, a high-profile defense attorney and former federal prosecutor, will be the lead attorney.
If that name sounds familiar, it might be because he also represented Ghislaine Maxwell in her sex trafficking trial related to Jeffrey Epstein. He requested an
early release for Bankman-Fried but was denied.

With the trial beginning, we’re witnessing how FTX’s story ends. But what’s on our mind is what happens to the investors and creditors affected by the collapse?
And what happens to the billions in crypto assets tied up in legal proceedings?
</item 8>

<item 9>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
FTX was a fraud “from the start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of
customer funds.” Follow along for all the latest news and regular updates from the trial.

The day started off promisingly for the defense as it cross-examined Gary Wang, the chief technology officer of FTX and co-owner of both FTX and Alameda.
Christian Everdell, one of Bankman-Fried’s defense attorneys, couldn’t undo the damage of last week’s code review. But he managed to shake the rust off long
enough to make Wang sound less reliable, drowning the jury in confusing technicalities.

Last week, Wang testified that Alameda got access to a special credit line and an option to take its balance into the negative without triggering liquidation —
something he alleged other accounts at FTX didn’t get. Everdell tried to undermine this claim by talking about the spot margin program, which let users lend
each other assets for margin trading.
</item 9>

<item 10>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I have been waiting for a juicy cross-examination, as I live for chaos and drama. I am beginning to think I am not going to get one.

Ellison had given, in her direct testimony, fairly damning evidence tying FTX CEO Sam Bankman-Fried to the conspiracy to take FTX customer funds. There were
fake balance sheets, one of which was sent to crypto lender Genesis. After a Genesis representative received the balance sheet, he texted Ellison to tell her
he’d spoken to Bankman-Fried — strongly suggesting that Bankman-Fried was aware of the contents of the fake balance sheet. Not great!

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.
</item 10>
=== END ITEM id=5f4ef9e733d19710 ===

=== ITEM id=2f930b1ec6304d62 ===
Gold sentences and facts:
Sentence 0: Now, Swift has shared that she has nothing to hide in her new relationship with Kelce.
  Fact 0.0: Swift has shared that she has nothing to hide in her new relationship with Kelce.
Sentence 1: Elsewhere in the conversation with Time, the “Anti-Hero” singer said that she tries not to let the paparazzi get to her, even though so many of her outings with pals go on to make headlines.
  Fact 1.0: The conversation with Time was with Swift, the "Anti-Hero" singer.
  Fact 1.1: Swift said that she tries not to let the paparazzi get to her.
  Fact 1.2: Swift said that so many of her outings with pals go on to make headlines.

Retrieved items:
<item 1>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
Elsewhere in the conversation with Time, the “Anti-Hero” singer said that she tries not to let the paparazzi get to her, even though so many of her outings with
pals go on to make headlines. “Over the years, I’ve learned I don’t have the time or bandwidth to get pressed about things that don’t matter. Yes, if I go out
to dinner, there’s going to be a whole chaotic situation outside the restaurant. But I still want to go to dinner with my friends,” she said.

She emphasised how her perspective about the media has changed over the years, adding: “Life is short. Have adventures. Me locking myself away in my house for a
lot of years - I’ll never get that time back. I’m more trusting now than I was six years ago.”

With his love life in the public eye, Kelce has also opened up about his relationship with Swift.
</item 1>

<item 2>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
“This all started when Travis very adorably put me on blast on his podcast, which I thought was metal as hell,” she explained. “We started hanging out right
after that. So we actually had a significant amount of time that no one knew, which I’m grateful for, because we got to get to know each other.”

Swift also confirmed that when she famously first attended Kelce’s game at Arrowhead Stadium in September, she was already dating the NFL star.

“By the time I went to that first game, we were a couple. I think some people think that they saw our first date at that game? We would never be psychotic
enough to hard launch a first date,” she said.

The “Blank Space” singer also acknowledged that although her love life continues to make headlines with every Kansas City Chiefs game she attends, she’s focused
on being there for her partner. She specified that she isn’t trying to hide her relationship from the public eye.
</item 2>

<item 3>
Fans spot Travis Kelce wearing Taylor Swift-themed friendship bracelet before she attended his game (The Independent - Life and Style,
2023-09-26T22:05:34+00:00)
Travis’ teammates also showed up to the after-party, as well as his mom, Donna Kelce. The party lasted until 2 am.”

The late-night outing came days after the NFL star officially addressed ongoing dating rumours about him and the “Anti-Hero” singer. During an episode of The
Pat McAfee Show on 21 September, he mocked his brother Jason Kelce for joking that he “100 per cent” believed his younger sibling was dating Swift.

“It’s hilarious how much traction this has actually gotten, right now it’s like a game of telephone,” Kelce said. “Where everybody’s whispering in each other’s
ears and hearing random stuff. No one actually knows what’s going on, especially when you got Jason Kelce on live television telling people just both sides - he
doesn’t know, it’s true, this and that.”

He also noted that he was still open to pursuing a relationship with Swift, revealing that he subtly asked if she’d want to attend one of his football games.
</item 3>

<item 4>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
In an interview withWSJ Magazine, published on 20 November, he described how much he admires her skills as a musician. “I’ve never been a man of words. Being
around her, seeing how smart Taylor is, has been f***ing mind-blowing. I’m learning every day,” he explained.

However, he also acknowledged the heavy public attention around his private life as a result of his relationship, noting he’s “never dated anyone with that kind
of aura around them”. But, according to Kelce, he’s not letting the media affect his relationship.

“But at the same time, I’m not running away from any of it,” he said. “The scrutiny she gets, how much she has a magnifying glass on her, every single day,
paparazzi outside her house, outside every restaurant she goes to, after every flight she gets off, and she’s just living, enjoying life. When she acts like
that I better not be the one acting all strange.”
</item 4>

<item 5>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
The “All Too Well” singer’s interview with Time marks her first time publicly speaking out about Kelce, who she’s been romantically linked to since this summer,
when the football tight end first confessed to attempting to give her his number.

While Swift has attended a few of Kelce’s games since their relationship started, he’s also gone on to support her career. In November, he made his way to
Buenos Aires, Argentina, to attend one of her Eras Tour shows. During the concert, Swift gave a shout-out to the Chiefs player when she changed her “Karma”
lyrics to reflect their relationship. “Karma is the guy on the Chiefs, coming straight home to me,” she sang, letting out a laugh as fans in the audience
screamed in response.

After the show, the “Style” singer was seen running into Kelce’s arms and kissing him, before he whisked her away backstage.
</item 5>

<item 6>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
She explained that she doesn’t necessarily pay attention to the cameras and fans around her in those stadiums because she is watching her boyfriend play.

(Denver Post via Getty Images)

“I’m just there to support Travis,” she said. “I have no awareness of if I’m being shown too much and pissing off a few dads, Brads, and Chads.”

When discussing how many Swifties have now started watching NFL games since she started dating Kelce, she quipped about how much she likes the sport. “Football
is awesome, it turns out,” she joked. “I’ve been missing out my whole life.”

Swift’s effect on the NFL didn’t go unnoticed in October, as one game between the Chiefs and New York Jets - which she attended with some of her famous friends
- became the most-watched Sunday NFL show since the Super Bowl LVII in February 2023.
</item 6>

<item 7>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
“I think some people think that they saw our first date at that game? We would never be psychotic enough to hard launch a first date,” Swift joked.

Back in April, it was revealed that Swift and British actor Joe Alwyn had broken up after six years of dating. The former couple were notoriously private, as
the Conversations with Friends star previously expressed he didn’t want to discuss their relationship because it “feeds into a weird part of the culture”.

Now, Swift has shared that she has nothing to hide in her new relationship with Kelce. “When you say a relationship is public, that means I’m going to see him
do what he loves, we’re showing up for each other, other people are there and we don’t care,” she said. “The opposite of that is you have to go to an extreme
amount of effort to make sure no one knows that you’re seeing someone. And we’re just proud of each other.”
</item 7>

<item 8>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
- Enchanted

Mahomes said he had not met Swift when asked in the postgame press conference, but he did meet her at the afterparty.

"Yea I met her. She's really cool. Good people," Mahomes said, via KSHB 41 in Kansas City. "But like Trav said, imma let them have their privacy and just keep
it moving."

Sept. 27: Kelce breaks his silence

"And they said speak now." -Speak Now

Kelce addressed Swift's attendance on his podcast, saying, "To see the slow-motion chest bumps, to see the high-fives with Mom, to see how Chiefs Kingdom was
all excited that she was there -- that s--- was absolutely hysterical. It's definitely a game I'll remember, that's for damn sure."

He is not going to speak too much more about the relationship, noting that he wants "to respect both of our lives."

"Yeah, my personal life -- that's not so personal.
</item 8>

<item 9>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
Some found issue with these changes, but the NFL said this is a "pop cultural moment" and they are acting as such.

"We frequently change our bios and profile imagery based on what's happening in and around our games, as well as culturally," the NFL wrote in a statement. "The
Taylor Swift and Travis Kelce news has been a pop cultural moment we've leaned into in real time, as it's an intersection of sport and entertainment, and we've
seen an incredible amount of positivity around the sport."

Oct. 6: Travis and Jason think the NFL is doing too much

The NFL is really digging into the Swift-Kelce coverage, and not everyone is a fan, including the people involved.

"I think it's fun when they show who's at the game," Travis said. "I think it brings a little bit more to the atmosphere, brings a little bit more to what
you're watching. But at the same time, they're overdoing it a little bit."
</item 9>

<item 10>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Taylor Swift has revealed when her relationship with Travis Kelce really started.

The 33-year-old singer spoke candidly about the romance during a recent interview with Time after she was named the magazine’s 2023 Person of the Year. Speaking
to the publication, she said she connected with Kelce in July, after he confessed on his podcast that he tried and failed to give her a friendship bracelet with
his phone number on it during one of her Eras Tour shows.
</item 10>

<item 11>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
"Yeah, my personal life -- that's not so personal. I did this to myself Jason, I know this. What's real is that you know it is my personal life. ... She's not
in the media as much as I am doing this show every single week."

Sept. 27: Jerry Jones comments on the Swift effect

Swift is getting the owners talking, too.

"It is hard to move that needle dramatically on a great feeling, a great attraction in the NFL," Jones said Wednesday on 105.3FM The Fan in Dallas. "We get a
lot of eye balls. She blew it off the charts. It is amazing. It makes you smile. But it just shows the depth of her following, especially with her core
constituency. We all, I think, felt the same way when she's sitting up there with [Travis Kelce's] mom and she's going nuts when he's playing and those hearts
are popping out everywhere.
</item 11>

<item 12>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
“Well I know for DAMN SURE that s*** about ‘having kids within the next year’ is NOT coming from Taylor’s side,” one claimed. “She’s got the Eras Tour booked
all through next year, and she’d rather die than cancel a show. But we do know who’s been public about looking for a ‘BREEDER.’”

The comments about Travis and Swift’s romance came days after they seemingly confirmed their relationship. On 22 October, Swift made her return to Arrowhead
Stadium to watch as the Kansas City Chiefs won their game against the Los Angeles Chargers. The occasion marked Swift’s fourth time attending one of Kelce’s
games, amid ongoing reports that they are dating.

Following the event, Chariah Gordon, the partner of Kelce’s teammate Mecole Hardman Jr, took to Instagram to share a snap of the singer and NFL player’s sweet
PDA moment. In the picture, Swift could be seen standing next to Kelce, reaching to kiss his cheek.
</item 12>

<item 13>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
She specified that she isn’t trying to hide her relationship from the public eye.

“When you say a relationship is public, that means I’m going to see him do what he loves, we’re showing up for each other, other people are there and we don’t
care,” she said. “The opposite of that is you have to go to an extreme amount of effort to make sure no one knows that you’re seeing someone. And we’re just
proud of each other.”

During the interview with Time, the Grammy winner addressed how her appearances at Kelce’s games are heavily publicised. So far, she’s attended five of Kelce’s
games, including one on 3 December, and she’s often seated in the Kelce family suite during the events.

“There’s a camera, like, a half-mile away, and you don’t know where it is, and you have no idea when the camera is putting you in the broadcast, so I don’t know
if I’m being shown 17 times or once,” she said.
</item 13>

<item 14>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Travis Kelce believes the National Football League’s coverage of his rumoured girlfriend Taylor Swift is a bit too much.

Following his game against the New York Jets on 1 October, the 33-year-old Kansas City Chiefs tight end opened up about the NFL broadcast on the most recent
episode of his podcast, New Heights with Jason and Travis Kelce.
</item 14>

<item 15>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
Not to mention her rumoured relationship with Kansas City Chiefs tight end Travis Kelce caused a 400 per cent spike in NFL jersey sales.

Since her first NFL appearance in September, Swift’s occasional attendance at Kelce’s games has received pushback from NFL fans who believe her presence is
distracting from the game itself. “I’m just there to support Travis,” Swift admitted. “I have no awareness of if I’m being shown too much and pissing off a few
dads, Brads, and Chads.”

She playfully added: “Football is awesome, it turns out. I’ve been missing out my whole life.”

The “Bad Blood” singer revealed that their romance began when Kelce gave her shoutout on his podcast, admitting he attempted to give Swift his phone number
after one of her Eras Tour shows. The pair immediately began “hanging out” and by the time she attended her first Chiefs game in September, they were already a
couple. “I think some people think that they saw our first date at that game?
</item 15>

<item 16>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
In the picture, Swift could be seen standing next to Kelce, reaching to kiss his cheek.

In addition to the kiss, the football star also had the perfect reaction to a fan calling him Swift’s boyfriend. After a fan shouted: “Let’s go Taylor’s
boyfriend” while Kelce was waiting for an elevator, he responded with a small smile on his face and by pumping his fist into the air.

Aside from their appearances at sports events, Swift and Kelce have also been photographed together on other occasions, including a date earlier this month in
New York City after their surprise appearances on the season 49 premiere of Saturday Night Live. At the time, sources alleged to Entertainment Tonight that,
during the date, Kelce got a little too close to Swift’s security personnel and allegedly told her bodyguard to step aside.

However, during an episode of his podcast, Kelce explained what he said to the security, and clarified that he didn’t push the bodyguard.
</item 16>

<item 17>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
Since then, Swift has released four “Taylor’s Version” albums: Fearless (Taylor’s Version) in April 2021, Red (Taylor’s Version) in November 2021, Speak Now
(Taylor’s Version) in July 2023, and 1989 (Taylor’s Version) in October 2023.

“It’s not lost on me that the two great catalysts for this happening were two horrendous things that happened to me,” Swift said, when asked about the success
of her tour. “The first was getting cancelled within an inch of my life and sanity. The second was having my life’s work taken away from me by someone who hates
me.”

While Swift is arguably more famous now than ever before, the Grammy winner revealed that the constant attention and swarms of paparazzi won’t stop her from
living her life. There’s also constant rumours surrounding her personal life, specifically rumours about her relationship with Alwyn that her publicist, Tree
Paine, was forced to publicly deny.
</item 17>

<item 18>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
"'Taylor wants a guy that's into his career, does his own thing, but is also supportive and understands her,' the source added, "and Travis fits those
qualities.'"

Sept. 25: Kelce jersey sales skyrocket

Call it what you want; I'll call it the Taylor Swift effect. Since Swift attended the Chiefs game, there was a 400% increase in Kelce jersey sales, his podcast
is No. 1 overall on Apple, he gained over 380,000 Instagram followers, and 24.3 million people watched the game, making it the No. 1 game last week, according
to Front Office Sports.

There has also been triple the "Chiefs" searches on web and triple the Chiefs ticket sales on Stubhub.

Sept. 25: Belichick weighs in on the matter



New England Patriots head coach does not always comment on situations that take place in the game, but he was fully ready with a sound bite on the Kelce-Swift
situation.
</item 18>

<item 19>
Travis Kelce says he tried to delete his ‘nonsense’ tweets before they went viral (The Independent - Life and Style, 2023-11-25T14:50:53+00:00)
In an interview withWSJ Magazine published on 20 November, Kelce described how much he admires Swift’s skills as a musician. “I’ve never been a man of words.
Being around her, seeing how smart Taylor is, has been f***ing mind-blowing. I’m learning every day,” he explained.

Although he acknowledged the public attention his personal life has received because he’s “never dated anyone with that kind of aura around them,” Kelce
specified that he’s not letting the media affect his relationship.

“But at the same time, I’m not running away from any of it,” he said. “The scrutiny she gets, how much she has a magnifying glass on her, every single day,
paparazzi outside her house, outside every restaurant she goes to, after every flight she gets off, and she’s just living, enjoying life.

“When she acts like that I better not be the one acting all strange.”
</item 19>

<item 20>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
24: Swift mingles with Donna Kelce



"Talkin' over a football team." - Mean

Swift already seems to be making friends with the family. Swift was sitting next to Donna in the box and the two were seen talking and laughing as the game went
along.

Sept. 24: Postgame interviews turn into Swiftie talk

The postgame press conference seemed more about Swift and Kelce than it did about the actual game. The media wanted any insight it could get into the
relationship and how Swift ended up at Arrowhead.

"He told me at the last minute," Mahomes said when asked if he knew Swift was coming. "There's some things with Trav where he kind of just says it and you don't
know if it's true or not. He says it so calmly. ... Friday he was like, 'Yeah, I think she's coming to the game this weekend,' and then moved about his
business."
</item 20>
=== END ITEM id=2f930b1ec6304d62 ===
