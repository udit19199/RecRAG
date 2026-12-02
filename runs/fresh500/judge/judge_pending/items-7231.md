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

=== ITEM id=d1b2c380d0858639 ===
Gold sentences and facts:
Sentence 0: FC Cincinnati won the Supporters' Shield as the regular season champion, confirmed on Wednesday despite suffering defeat.
  Fact 0.0: FC Cincinnati won the Supporters' Shield as the regular season champion.
  Fact 0.1: FC Cincinnati's regular season championship was confirmed on Wednesday.
  Fact 0.2: FC Cincinnati suffered a defeat on the day its championship was confirmed.
Sentence 1: A tap-in, then, for Ratcliffe is to remedy this by opening and maintaining a regular line into supporters.
  Fact 1.0: A tap-in for Ratcliffe is to remedy this by opening a regular line into supporters.
  Fact 1.1: A tap-in for Ratcliffe is to remedy this by maintaining a regular line into supporters.

Retrieved items:
<item 1>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
5 Ratcliffe already owns Nice in France and Lausanne in Switzerland Credit: AFP

Initially it was hoped the bidding process would be concluded in time for the summer transfer window, but the longer it dragged on, prompting several
large-scale protests from United fans, the more apparent it became that Joel and Avram were reluctant sellers, as revealed by talkSPORT in March.

Sheikh Jassim’s public statement promising to restore United ‘to former glories’ was also seen as thinly-veiled swipe at the Glazers, which did not help his
negotiating hand.

The Qatari banker’s patience finally snapped and his withdrawal from the bidding process at the end of last week has left the pathway clear for Ratcliffe to
complete what he has always viewed as his dream purchase.

WHAT ARE THE NEXT STEPS FOR RATCLIFFE?

talkSPORT understands Ratcliffe, having originally wanted a much larger up-front stake, has an agreement in principle to buy a 25 per cent share in United.
</item 1>

<item 2>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
All three players left Nice this summer. Newcastle’s sporting director, Dan Ashworth, and Paul Mitchell, Monaco’s sporting director until March, are among those
mentioned in dispatches as a potential Murtough replacement.

Can any CEO make United a best-in-class elite club again?

Blanc, who has an MBA from Harvard, is billed as the “Lionel Messi of business” by Nice’s chief executive, Fabrice Bocquet. At 60 years old Blanc has been the
Juventus CEO and president, CEO at Paris Saint‑Germain and French Tennis, and the executive overseeing the Tour de France. But once he or whoever becomes
Arnold’s successor is in place, it will dawn rapidly that United are a one-off hydra-headed beast of a club which is treacherously difficult to control. And
there is this, too: across town Manchester City have accrued six championships since United’s last in 2013 and boast a commercial operation that leaves
Ratcliffe’s new concern light years behind.
</item 2>

<item 3>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
@fccincinnati goalkeeper @roman_413 had nothing but praise for @LuchoAcosta94 and Pat Noonan 🟠🔵 pic.twitter.com/Xyp2ozr7n5 — CBS Sports Golazo ⚽️
(@CBSSportsGolazo) October 3, 2023

1 hour 15 mins to kick: Lionel Messi was nominated for not only MLS Newcomer of the Year for the 2023 season, but also 2023 MLS MVP.

Laughable doesn't even begin to describe that blatant PR move, considering that most of the damage Messi has done for Inter Miami has come in Cup competitions.
He has one goal and two assists in 247 minutes of play in actual MLS competition. Lionel Messi has been fun, but let's hope the league doesn't make a mockery of
itself by actually giving Messi either honor.
</item 3>

<item 4>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
after newsletter promotion

This is what Ten Hag has overseen in recent weeks as the protracted sale of the club has entered a new phase, with Sir Jim Ratcliffe’s bid to buy 25% for an
inflated £1.3bn in return for control of football policy expected to go through imminently. But despite any implications this may have for the futures of Ten
Hag’s players, the manager himself does not think the matter is a distraction.

Bruno Fernandes volleys home for Manchester United against Burnley – one of two goals he has scored for the club this season. Photograph: Matthew
Peters/Manchester United/Getty Images

“Of course, they are committed to the club but especially they are committed to this team,” Ten Hag says. “They want to be successful and are therefore aware
you need [to focus on] the team, your teammates. That is how the players are thinking and they are not thinking about strategic reviews or structures or
whatever.”

On Sunday at 3.30pm we will find out just how focused United’s players are.
</item 4>

<item 5>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Officially the fourth time they've hit the woodwork, although this one wasn't quite as dramatic.

89th min: Lionel Messi draws a very contentious foul by Yuya Kubo whose tackle from behind looked clean but draws a whistle regardless. Messi's delivery from a
deep central position is floated in and headed out by Matt Miazga for a corner.

The ensuing set-piece is played short and eventually comes to Messi whose deep delivery is seeking the far corner but nervously tapped wide by Roman Celentano.
Eventually, a foul by Messi ends the chance and leaves Santiago Arias rolling around on the ground.

88th min: Two more changes for FC Cincinnati as Dominique Badji enters for Luciano Acosta, whose night is done a few minutes early despite trailing by a goal in
the Golden Boot race. Malik Pinto also comes on for Brandon Vazquez.
</item 5>

<item 6>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
That raises doubts over the future of current sporting director John Murtough and chief executive Richard Arnold, although manager Erik ten Hag is believed to
be on a solid footing despite United’s poor start to the season.

Expect Sir Dave Brailsford, the mastermind behind Team GB’s cycling success at the London 2012 Olympics and director of sport for Ratcliffe’s company INEOS, to
have a prominent role in any reshuffle.

Ratcliffe also has ambitious plans to upgrade Old Trafford and turn it into a 90,000-seat stadium.

He wants the deal ratified in time for the January transfer window, however due to FFP concerns, there is no guarantees United will be able to spend big.

Despite the fact he turns 71 a day before the board meeting, it appears Ratcliffe’s plans centre around long-term stability and success rather than a short-term
turnaround in United’s fortunes.
</item 6>

<item 7>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
1 hour 30 mins to kick: As if Inter Miami's predicament tonight wasn't difficult enough, requiring a victory to keep their playoff hopes alive, it will have to
come against the best team in Major League Soccer through the 2023 regular season.

FC Cincinnati won the Supporters' Shield as the regular season champion, confirmed on Wednesday despite suffering defeat. It's been an exceptional season for
the club, and they won't stop here just because they have nothing tangible left to gain over the final few matches.

Campeones!!! 🏆⚽️🏆 2023 supporters’ shield winners 🟠🔵 pic.twitter.com/96ckfHkKEp — Santiago Arias (@santiagoarias13) October 7, 2023

1 hour 45 mins to kick: It's Fan Appreciation Night at DRV PNK Stadium, where they're giving out Inter Miami bucket hats to the first few fans through the
gates.
</item 7>

<item 8>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
30th min: Chance, Inter Miami! Facundo Farias forces Roman Celentano into a full-stretch save! A right-footed blast sees the FC Cincinnati goalkeeper make his
first big stop. It's an utter siege from Inter Miami through the opening half-hour! Supporters' Shield winners FC Cincinnati have barely survived thus far!

28th min: Obinna Nwobodo is booked for a very late tackle on Facundo Farias in transition. He has to watch himself, as he gives the referee a sarcastic
applause, which is a good way to draw the official's ire and get sent off.

26th min: Inter Miami have another good set-piece opportunity as the rain begins to fall hard at Inter Miami. It's really coming down in South Florida, and more
could be on the way. Sergio Busquets takes it and blasts it straight into the wall.

Inter Miami fans chant "Mess, Messi" as they have a free kick!
</item 8>

<item 9>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Which, as the German champions have not lost in 40 group-stage games in this competition and United have not beaten anyone resembling a top team this season,
always felt unlikely.

This was far from their worst performance of the season, nowhere near as bad as Bournemouth or Crystal Palace or Newcastle, or the other defeat to Newcastle.
They were not as self-destructive as they had been in Denmark and Turkey and at home to Galatasaray. But they still lost.

Harry Maguire’s injury forced him off the pitch as 36-year-old Jonny Evans replaced him (EPA)

And they still went out, with four points, in fourth place. Go back a couple of months and Raphael Varane had said United could win the Champions League. On a
night when Ten Hag seemed to revise his opinion of the quadruple Champions League winner, the defender may need a rethink. Instead, United won a lone game in it
and even that required a penalty save to deny FC Copenhagen a draw.
</item 9>

<item 10>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
"In high ball regains, we are a top of the Premier League. In the middle [of the pitch] ball regains, we are top. The pressing is very good. So that's not the
truth, what he [Carragher] is telling."

Please use Chrome browser for a more accessible video player FREE TO WATCH: Highlights from Sheffield United’s Premier League clash with Manchester United

In a fortnight where United have picked up three straight wins against Brentford, Sheffield United and FC Copenhagen, albeit via far from convincing
performances, Christian Eriksen said United still need to find their "balance and routines" this season.

Asked about those comments, Ten Hag said: "We are in the right direction. We have a way to go. I see positives but I see negatives.

"What Christian is referring to is we are not consistently in possession on the level where we can be. Like Arsenal away, the first 30 minutes in Bayern Munich
away. We should do this on a consistent basis.
</item 10>

<item 11>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
We remember Onana also diving out of the way of the ball in Istanbul. Casemiro’s red card, lost leads in Manchester, Marcus Rashford unfairly convicted of a
venomous stamp in Copenhagen, when frankly, he’s just not that kind of semi-interested footballer.

And yet with both group games blank at half-time United were still just one goal away here from going through to the last 16, which really would have made for
an excellent punchline. It wasn’t to be. For all their own flaws Bayern are basically a good version of whatever it is United are attempting to piece together.
Kimmich‑Goretzka‑Musiala is an A grade version of Amrabat‑McTominay‑Fernandes. Manuel Neuer is the thing Onana is trying so earnestly to be. Bayern actually did
go ahead and sign Harry Kane.

Harry Kane (centre) and his Bayern Munich teammates applaud fans after their Champions League victory at Old Trafford.
</item 11>

<item 12>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
No family member has given a press conference or interview during their 18-year tenure. Ratcliffe has arrived on a ticket of, partly, being the local lad made
good (Failsworth, where he was born, is next to Newton Heath, United’s birthplace) so if he proves as silent as the Americans then this will be: a) poor PR; and
b) just plain poor. Football fans can be classed as the most loyal citizens of any society but even the faith of United enthusiasts has been stretched by the
cold relationship created by the Glazers’ stance regarding communication. A tap-in, then, for Ratcliffe is to remedy this by opening and maintaining a regular
line into supporters.

The Glazer family have little relationship with the Manchester United fans – something Ratcliffe would do well to avoid.
</item 12>

<item 13>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
1 hour to kickoff: With lineups still yet to be released, let's take a look at one player who is, in fact, an MVP candidate for this year.

FC Cincinnati forward Luciano Acosta is one back of Denis Bouanga for the MLS goal scoring lead with two matches left, sitting on 16 for the year. With 13
assists alongside that, his 29 total goal contributions are best in the league, above the 27 of Thiago Almada and 25 of Hany Mukhtar. Acosta ranks as the
second-highest rated player by WhoScored this season across all of Major League Soccer.

You wonder if he's going to be rested tonight with the Supporters' Shield and No. 1 seed locked up. It would be devastating for him to be injured in a
meaningless game, regardless of the opponent.

"Luciano Acosta's the MVP... He's been an unbelievable player for us this year."
</item 13>

<item 14>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
Erik ten Hag has disagreed with Jamie Carragher's comments that Manchester United are going backwards this season - by saying the statistics show that his team
has actually improved.

United host local rivals Manchester City in a Super Sunday derby this weekend, live on Sky Sports with kick-off at 3.30pm, in the latest acid test to see how
far Ten Hag's side have improved from last season.

In his column in The Daily Telegraph, Carragher said United's summer signings have led to the club becoming "stale" - and that Ten Hag should now be questioned
about whether he can get the best out of his squad.

But in his pre-match press conference for the City game, Ten Hag hit back at those claims.

"In possession we have to do better, but there are reasons and I don't go into them, but everyone is seeing why. But there are also facts so I disagree [with
Carragher], we are much better," said Ten Hag.

"In high ball regains, we are a top of the Premier League.
</item 14>

<item 15>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Inter Miami were in simply too big of a hole in the MLS playoff race, one which even Lionel Messi couldn’t drag them out of.

With two matches remaining in the season, Inter Miami have been officially eliminated from the MLS playoff race, with Supporters’ Shield winners FC Cincinnati
dealing the deathblow with a 1-0 victory at DRV PNK Stadium.

The match had every hallmark of what made Inter Miami a flawed side when Lionel Messi arrived. Inter Miami utterly dominated the first half, but could not find
the breakthrough, instead hitting the woodwork three separate times in the opening half-hour and four overall in the match. On the other end, Drake Callender
was nothing short of sensational in goal, but even his heroics were just not enough to stymie the electric counter-attack that FC Cincinnati possess.
</item 15>

<item 16>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
FC Cincinnati are otherwise light on availability concerns, with only a leg injury for Arquimides Ordonez and a long-term injury to young midfielder Stiven
Jimenez to worry about.

Talisman forward Luciano Acosta was partially rested midweek, coming off the bench to score the team's only goal against the Red Bulls in 32 minutes of play, so
he is ready to go as he chases the league's Golden Boot award. Also rested midweek was Alvaro Barreal who leads the team in minutes and also logged just 32 of
them on Wednesday.

FC Cincinnati starting lineup (5-3-2): Celentano (GK) — Arias, Hagglund, Miazga, Murphy, Barreal — Nwobodo, Acosta, Moreno — Vazquez, Santos.

FC Cincinnati subs (9): Kann (GK), Kubo, Mosquera, Angulo, Badji, Pinto, Halsey, Valenzuela, Boupendza.
</item 16>

<item 17>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Manchester United’s century old stadium needs an upgrade. Photograph: Greig Cowie/Shutterstock

Communications

The Glazers treat a microphone or TV camera as United fans do Liverpool or Manchester City: as a fierce enemy. No family member has given a press conference or
interview during their 18-year tenure.
</item 17>

<item 18>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Photograph: Michael Regan/Getty Images

Ensuring a working relationship with the Glazers

For paying an overpriced £1.3bn for his 25% Ratcliffe obtains a major element of control but still the Glazers remain majority owners. The 71-year-old oversees
football policy but these do not exist in a vacuum given that the commercial side affects this and vice versa. Ratcliffe accepts Manchester United have an
impressive revenue-based model that makes the club akin to a cash machine but he is not enamoured of how the money generated is invested – primarily in the
squad. What happens then, for example, if Ten Hag wants a new midfield ace, Ratcliffe agrees but the Glazers cite a downturn in income and thus seek to block
the signing?
</item 18>

<item 19>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Old Trafford (and the training ground)

To find an apt shorthand for the lurching ship that is United, end the search at the roof of their stadium where on Manchester’s (many) wet days rain leaks
through. Old Trafford remains a storied venue but as it continues to crumble the tale of disrepair has become a central narrative in its recent history. As
Premier League titles have become scarce (zero in a decade) the tale of neglect of a ground that dates to 1910 is emblematic of the Glazers’ quasi‑absentee
proprietorship. Ratcliffe will invest $300m (£237m) into infrastructure but this is small beer when considering the multibillion-pound facelift or new venue
required. There is also the cramped Carrington base: as on Sir Matt Busby Way, the footprint is large at the training ground but the configuration and
facilities are ageing – badly.
</item 19>

<item 20>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Álvaro Barreal off the rebound to give @fccincinnati the lead late against Inter Miami. pic.twitter.com/DpZEQ2O01H — Major League Soccer (@MLS) October 8, 2023

76th min: Two more changes for Inter Miami, as Josef Martinez is curiously withdrawn, replaced by Nick Stefanelli. Robert Taylor also enters for DeAndre Yedlin.
They have to win to stay alive in the MLS playoff race.

67th min: Chance, FC Cincinnati! ANOTHER BONKERS SAVE BY DRAKE CALLENDER! HE'S UNBEATABLE TONIGHT! Aaron Boupendza crosses to Brandon Vazquez on the counter,
and while the latter is clean through on goal, Callender comes across his goal to make a sensational stop!

The flag goes up, meaning it won't count as a save, but the replay looked incredibly close, so Callender's stop means that VAR does not have a chance to
intervene.
</item 20>
=== END ITEM id=d1b2c380d0858639 ===

=== ITEM id=ae274eefb7654fe4 ===
Gold sentences and facts:
Sentence 0: But given Amazon’s immense resources, you’re able to build factories, ground up.
  Fact 0.0: Given Amazon's immense resources, a person is able to build factories from the ground up.
Sentence 1: You can get this two-pack at Amazon for $15.99, so you can keep one at home and then put the other in a bag you bring around during everyday travels.
  Fact 1.0: A two-pack is available at Amazon for $15.99.
  Fact 1.1: The two-pack lets a buyer keep one at home and put the other in a bag brought around during everyday travels.
Sentence 2: During Prime Day this past summer, Amazon introduced invite-only deals—a system to help make it easier for Prime members to access deals that are expected to sell out quickly—and the company brought it back for Prime Big Deal Days.
  Fact 2.0: During Prime Day this past summer, Amazon introduced invite-only deals.
  Fact 2.1: The invite-only deals are a system to help Prime members access deals expected to sell out quickly.
  Fact 2.2: Amazon brought back the invite-only deals for Prime Big Deal Days.
Sentence 3: “Selling on Amazon is a life-changing opportunity and the amount of sellers that throw stones at the platform is astounding,” one user wrote.
  Fact 3.0: A user wrote that selling on Amazon is a life-changing opportunity.
  Fact 3.1: A user wrote that the amount of sellers that throw stones at the platform is astounding.

Retrieved items:
<item 1>
SoftBank Corp takes 51% of Cubic Telecom for $513M to drive into the connected car world (TechCrunch, 2023-12-05T07:24:23+00:00)
The bigger gap in the market that the company has been targeting and building to plug for the last several years has been that, while tech companies and
automakers have been working on ways to build more functionality into vehicles — whether that be more clever ways to manage and respond to diagnostics on the
vehicle, or give you an easier way to listen to Spotify, or to help drive a car altogether — the piece that has remained more tricky is the internet
connectivity to make all of that work.

Typically, car makers will have to cut deals with individual carriers region-by-region, which is time-consuming, costly and does nothing for creating a seamless
experience at the front end for users, either. Cubic’s platform acts as a wholesale aggregator, and it essentially helps to manage all of that automatically and
at a lower cost, so that cars come delivered into a market ready to use, and if those cars are then driven into another region, they will continue to work
there, too.
</item 1>

<item 2>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It fluctuates in price very often, but it's still a good deal.

Satechi's fold-up wireless charging stand has a 10,000-mAh capacity (complete with LEDs to show you how much juice you have left) and can wirelessly charge both
your phone and a wireless earbuds case (as long as it's Qi-certified). There's also a USB-C port to power up a third device. The only gripe we have is that it's
slow—delivering 10 watts of wireless charging power for phones (7.5 watts for iPhones), 5 watts for earbuds, and 10 watts via the USB-C port.

Apple 35-Watt Dual USB-C Port Compact Power Adapter Photograph: Apple

Apple's dual USB-C port power adapter is an essential accessory if you have a tendency to forget to pack chargers for your devices on the go. With two USB-C
ports, you can use it to recharge both your iPhone and MacBook simultaneously.
</item 2>

<item 3>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 3>

<item 4>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
It has evolved into working in humanitarian aid, delivering emergency food supplies to people in need in Afghanistan and Turkey.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Another superconductor disappointment: Tim writes that a new, supposedly room-temperature superconducting material isn’t what the scientific community hoped it
would be. With the Nature-published paper detailing the material facing retraction, the odds of researchers discovering a room-temperature superconductor are
looking even longer.

Klarna inches toward an IPO: Mary Ann and Alex write that Swedish fintech Klarna is taking steps toward an eventual IPO. The company has initiated a process for
a legal entity restructuring to set up a holding company in the U.K.
</item 4>

<item 5>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Not Sonos fast there: Audio company Sonos scored a big $32.5 million win against Google a while back. Now it transpires that the company’s patents were deemed
unenforceable and invalid. Whoops. A federal judge threw out the $32.5 million win this week.

When it clicks, it really clicks: We took a deep look at Pixel 8, and our team discovered that it delivers solid performance and design upgrades. The camera got
a particularly enthusiastic shout-out, with Darrell declaring that Google’s Pixel 8 Pro camera is the new mobile photography champ, and Brian waxing lyrical
about the phone’s picture-snapper in “The camera’s still the thing.”

Who needs computers anyway?: It seems like all our mobile devices may be starting to cannibalize sales of personal computers — Ron reports that PC shipments
decline slows in Q3 2023 and that Apple’s sales plunge over 23%.

Let’s get together

Reddit’s API-powered chaos continues, but it appears that things are starting to resolve a little.
</item 5>

<item 6>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
After all, that would require Gogoro to set up a swapping network in those regions. But if so, it would signal a new revenue stream for the company, which has
been struggling to reach profitability amid softening demand and large investments into international expansion.

— Rebecca Bellan

Deal of the week

Well this is a fun one.

Flexport is in talks to acquire the technology of Convoy, the once buzzy digital freight startup that abruptly shuttered after failing to find a buyer. This
possible deal, which was reported by WSJ, didn’t have any other details, but it still made me raise an eyebrow.

Lest you forget, Flexport founder Ryan Petersen just took back the CEO title after his hand-picked successor was pushed out. Petersen’s big message has been
getting the company’s financial house back in order and has criticized former CEO Dave Clark of overspending, specifically around hiring and expanding too
quickly.
</item 6>

<item 7>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
There's even a built-in display to monitor stats like temperature and remaining battery percentage.

This heavy metal brick is a good option for charging laptops and smaller gadgets. It packs 20,000 mAh and supports a wide variety of fast charging standards.
There is one USB-C PD port rated at 65 watts, two USB-A QC ports at 30 watts apiece, and a micro-USB input (though you are best using the USB-C to recharge it).
We haven't seen it go on sale very often.

This travel kit from ESR works well if you want something that can prop your iPhone in portrait or landscape orientation. It can also display your Apple Watch
in Nightstand mode, so you can peek and see how long before you must get out of bed. The main body folds open with a MagSafe charging pad for your iPhone and a
slot behind for your AirPods. We have seen this dip a little lower, but this is still a solid deal.
</item 7>

<item 8>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
You can just take it off to wirelessly charge your device.

This cable can do it all, which is why it's currently sitting at the top of our Best USB-C Cables guide. It can deliver 100 watts, transfer data at up to 40
Gbps, and serve an 8K display (or two 4K displays). It supports DisplayPort Alt Mode (DP Alt Mode), USB Power Delivery (USB-PD), and PPS, and it is
backward-compatible with all earlier standards. It's pricey, even with the discount, but it rarely dips this low. This is also the longest size; the shorter one
is also on sale.

The Creator Kit acts as the link between your phone and various mounting solutions. It comes with a magnetic locking mount that works with the Peak Design
SlimLink phone case and a few different mounting options including a Peak Design Arca quick-release plate, a GoPro mount adapter, and a 1/4-inch tripod mount.
</item 8>

<item 9>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
In terms of tablets, picking either of the two power bank options we recommend below should be a good fit for what you may have. For reference, all iPads
currently ship with 20 W power adapters, and so far, tablets from other manufacturers like Samsung and Amazon haven’t deviated far from that charging speed.

Whichever you choose, it never hurts to get some extra USB-C-to-USB-C cables. You can get this two-pack at Amazon for $15.99, so you can keep one at home and
then put the other in a bag you bring around during everyday travels.

Best power bank for your Switch

The Nintendo Switch console with detachable Joy-Cons can receive a maximum of 18 W through its USB-C charging port (the Switch Lite is slightly less demanding).
So, the very same compact power bank we recommend for phones and tablets can be used to charge your Switch.

Same note as before: We suggest buying more charging cables than you’ll immediately need (stow one permanently in the bag you frequently use).
</item 9>

<item 10>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
With two USB-C ports, you can use it to recharge both your MacBook and iPhone simultaneously. Rated at 35 watts, it's also powerful enough to recharge an iPhone
15 Pro Max or iPad Pro.

This is one of our favorite MagSafe wireless chargers. It delivers the maximum 15-watt charging speed possible, sits securely on your desk, and can charge an
Apple Watch too. It doesn't come with a power adapter, but it does include a USB-C-to-USB-C cable.

If you prefer a mount on your dash or windshield and have an iPhone 12 or later, iOttie's Velox Pro Magnetic Wireless Cooling Charger is a great option. The
suction cup attaches to a windshield or dashboard pad (and proved secure in our testing) and the telescopic arm delivers a wide range of movement for the ideal
position. It only maxes out at 7.5 watts for charging, but the USB-C charging cable can be removed when the iPhone is fully charged.
</item 10>

<item 11>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Whenever you come back to your workstation with your MacBook, all you have to do is plug it in and you instantly have a multi-monitor setup. With an output of
up to 60 watts, you can use the dock to charge your laptop too.

Claiming the top spot in our Best USB Flash Drives guide, the SanDisk Extreme Pro balances speed, reliability, and price. The sleek aluminum case has a loop for
attaching it to a keyring and a slider to push out the USB-A plug. It is fast, performs reliably (we've been using one regularly for two years), and comes with
a lifetime warranty.

Best Prime Day Tablet Deals

Photograph: OnePlus

The OnePlus Pad (8/10, WIRED Recommends) is one of the few Android tablets we think is a worthy iPad alternative. It offers good performance, has great battery
life, and an excellent 144-Hz, 11.6-inch LCD display.
</item 11>

<item 12>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
You can get this two-pack of 100 W-ready, six-foot-long, USB-C-to-C cables at Amazon for $15.99.

Related The best Nintendo Switch accessories

Best power bank for your Steam Deck

Each Steam Deck console includes a 45 W USB-C wall adapter, so it’s a good idea to find a power bank that can meet that power level when you’re on the go.
Thankfully, some options exist that can do this. One thing to note during your search is that only batteries that support the PD 3.0 spec, including the two
options below, can recharge the Steam Deck at its fastest speed.

Related The best Steam Deck accessories

Best portable charger for your laptop

The number of laptops that can recharge via USB-C is growing, making it possible to use the same charger to refill your laptop as you do your phone or Nintendo
Switch. For instance, Apple’s entire MacBook lineup allows it, as do several popular Windows laptops, like the Dell XPS 13, Razer’s Blade gaming laptop, and
more.
</item 12>

<item 13>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Backbone says the USB-C models will work with Apple’s new iPhone 15 lineup as well.

Crucial MX500

The Crucial MX500 internal drive is on sale for $46 right now. It's been an Engadget favorite for a while thanks to its sequential read speeds of 560MB/s and a
standard 2.5-inch design that should make it easy to swap in for your desktop's or laptop's used-up drive.

Your October Prime Day Shopping Guide: See all of our Prime Day coverage. Shop the best Prime Day deals on Yahoo Life. Follow Engadget for Prime Day tech deals.
Learn about Prime Day trends on In The Know. Hear from Autoblog’s experts on the best Fall Prime Day deals for your car, garage, and home, and find Prime Day
sales to shop on AOL, handpicked just for you.
</item 13>

<item 14>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can also use it to power up
smartphones, tablets, and other gadgets.

for $7.99 ($12 off) at Amazon. The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can
also use it to power up smartphones, tablets, and other gadgets. PopSockets is taking 25 percent off various grips, mounts, cases, and other accessories,
including this PopGrip for MagSafe phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer.

phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer. The worst thing about AirTags is you need something to stick them
in. Here’s a pack of four AirTag keychain holders for $8.91.
</item 14>

<item 15>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Older buildings especially suffer from what I can only describe as loose socket syndrome, where those very convenient modern boxy socket extenders with five
different USB and USB-C charging ports simply cannot stay in place and fall right out of the wall because they’re too heavy. After one (totally pleasant)
vacation where I had to charge my phone, watch, AirPods, and laptop in a weird corner of my room with the plug-in charging hub propped up on a strategically
balanced mountain of books and sham pillows, I bought this Anker combination extension cord / power strip. It’s not a full power strip — just a cube with a few
sockets along with USB and USB-C charging ports at the end of a five-foot cable. I’ve brought it on a few trips since then. It takes up extra space in my
suitcase but each time has left me feeling vindicated about the purchase.

The three prongs at the end of the cable are static, rather than folding flat for easy packing.
</item 15>

<item 16>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.

If Flexport acquires the technology, the company plans to restore Convoy’s trucking services for as many customers and partners as possible, according to WSJ’s
source. And folks, that’s going to cost money. Is Petersen’s reign of financial frugality already over?

Other deals that got my attention …

Faction, the driverless tech developer, raised an undisclosed amount in a round led by TDK Ventures. Ducera Partners, Trucks Venture Capital and Fifty Years
also joined the round.

Ola Electric raised $384.4 million in a funding round, which included about $240 million in debt. Singapore’s sovereign wealth fund Temasek led the funding
round and Indian government-backed lender State Bank of India bankrolled the debt.
</item 16>

<item 17>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
This is also the lowest price we've tracked, yet.

If you're constantly working on the go, a portable monitor is a great way to get more screen real estate. This one from Mobile Pixels attaches to your laptop
screen using magnets (you'll have to be comfortable with sticking and leaving adhesive magnets on the back of your laptop) and connects via a USB-C cable.
Simply slide it out to reveal a 13-inch display. It adds some bulk and thickness to your laptop, but you can remove it when it's not in use.

We love this laptop stand for those who prefer working from your bed or couch. The stand's height isn't adjustable, but you have the option to raise the base to
position it at the best angle for typing, watching a movie on a tablet, or sketching. There's also extra space for your coffee mug and a small drawer for
storing knickknacks.

Twelve South StayGo Mini USB-C Hub Photograph: Twelve South

We've used this hub with iPads, but it's also great for MacBooks.
</item 17>

<item 18>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
If you want to stay powered up on your travels, you need a travel adapter, and this one from Epicka is the budget pick in our Best Travel Adapters guide. It
works in more than 150 countries and has four USB-A ports on the bottom, plus a 15-watt USB-C port on the side. It has dropped this low before, but not for a
while.

Get not one, not two, but four of our favorite smart bulbs for the best price we've seen all year. These smart bulbs are easy to use, beautifully vibrant, comes
with a variety of present colors, and work with Amazon Alexa and Google Assistant.

Photograph: Nanoleaf

We love this light kit for adding fun ambient lighting to any room. Each hexagon is its own light, so you can control and customize the hexagons into just about
any design of your choosing—both in color schemes. and onto your wall. Just grab a level to make sure you put them on straight!
</item 18>

<item 19>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It clicks right into the bottom of your device, and even comes in fun colors. This model has a 12-watt Lightning connector but there is a 22.5-watt USB-C
version for the iPhone 15 or Android phones for $22 ($10 off). Both connectors fold away when you aren't using them. If you use a particularly thick case, this
may not work. You'll likely be able to charge most phones fully once before needing to recharge the power bank itself via the included USB-C cable.

We are big fans of the Backbone One (8/10, WIRED recommends) and it appears in our Best Mobile Game Controllers guide. It slides open to cradle your phone and
is very responsive, with buttons and bumpers that feel nice and clicky. The USB-C version that is on sale will work with most Android phones and the new iPhone
15 range.

This 2-in-1 charger is featured in our guide to the Best MagSafe Accessories. The price matches the lowest we have tracked.
</item 19>

<item 20>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We have seen this dip a little lower, but this is still a solid deal.

The unusual design of Satechi's fold-up wireless charging stand allows it to charge both phones and a wireless earbuds case (if it supports Qi wireless
charging), plus a USB-C port to plug in a third device—not bad for a device that fits in your bag. It has a 10,000-mAh capacity with LEDs to show how much juice
is left. The downside is that it is slow, offering up to 10 watts of wireless charging power for phones (7.5 watts for iPhones), 5 watts for earbuds, and 10
watts from the USB-C port.

Best Prime Day Headphone Deals

Photograph: Sony

While its predecessor was one of the best pairs of wireless earbuds around, the WF-1000XM5 (7/10, WIRED Recommends) is still no slouch. They produce balanced
sound, are comfortable to wear, and have active noise cancellation.
</item 20>
=== END ITEM id=ae274eefb7654fe4 ===

=== ITEM id=888e79f71db597a6 ===
Gold sentences and facts:
Sentence 0: Washington beat Oregon in the Pac-12 championship on Friday, and that knocks the Ducks into the two-loss pileup and out of the CFP picture.
  Fact 0.0: Washington beat Oregon in the Pac-12 championship on Friday.
  Fact 0.1: That result knocks the Ducks into the two-loss pileup.
  Fact 0.2: That result knocks the Ducks out of the CFP picture.
Sentence 1: 23 LSU, which has now lost two games already after opening the year as a playoff contender.
  Fact 1.0: LSU is ranked 23.
  Fact 1.1: LSU has now lost two games already.
  Fact 1.2: LSU opened the year as a playoff contender.

Retrieved items:
<item 1>
College football odds, lines, schedule for Week 6: Texas, Alabama, Notre Dame among favorites in ranked games (CBSSports.com, 2023-10-01T22:41:50+00:00)
23 LSU, which has now lost two games already after opening the year as a playoff contender.

The fourth and final AP Top 25 matchup of the day will be contested in ACC territory when No. 25 Louisville, sitting 5-0 in its first season under coach Jeff
Brohm, sees No. 10 Notre Dame roll into town. The Fighting Irish are looking to secure a second ranked victory in as many weeks and remain in the playoff hunt
after pulling off a comeback win at Duke in Week 5.

Betting lines for those battles and other key Week 6 matchups were released on Sunday, so let's dive in on what the oddsmakers have given us.

Odds via SportsLine consensus

No. 12 Oklahoma vs. No. 3 Texas (-5.5), Dallas: Always among college football's top spectacles, this year's Red River Rivalry could may serve as the Big 12
Championship Game preview.
</item 1>

<item 2>
Can Alabama make College Football Playoff? How Texas, Oregon losses could impact Tide's 2023 chances (Sporting News, 2023-12-01T22:23:03+00:00)
Alabama (12-1) vs. Texas (12-1)

Scenario No. 3 is the one everyone could be talking about. Washington, Florida State and Michigan win. Texas wins, too. That means there are three unbeatens and
the committee must pick among the Longhorns, Crimson Tide and Bulldogs for the fourth spot. Texas beat Alabama at Bryant-Denny Stadium on Sept. 9. No matter how
you try to talk around that, it might not happen for the Crimson Tide.

Alabama (12-1) vs. Florida State (13-0)

If Saban cannot win the argument with Texas, then would he try to target Florida State instead? The Seminoles might be playing with a backup quarterback in Tate
Rodamaker, but they beat LSU in Week 1. That victory would be worth cashing in at this point.

Alabama strength of schedule

According to ESPN, the Crimson Tide rank sixth in the Football Power Index. Texas is No.
</item 2>

<item 3>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
Better teams have been left out in the past than this Alabama team because losses had consequences.

Alabama’s loss to Texas didn’t have a consequence because we’re enamored with the SEC and what it means to beat Georgia. It didn’t matter that Alabama — though
perceived to be an entirely different team in September — lost to the Longhorns. That game could have been a Playoff game in September. It turns out it was an
exhibition.

There are plenty of people who are against the expansion of the field to 12 because of the sanctity of the regular season. But if the games in the regular
season aren’t going to matter when it comes to picking the final four, then there are no consequences for expanding to 12.

Advertisement

The regular season didn’t decide who made it this year. Thirteen people did.

The games mattered. The results didn’t.

(Photo of Mike Norvell: Isaiah Vazquez / Getty Images)
</item 3>

<item 4>
Can Alabama make College Football Playoff? How Texas, Oregon losses could impact Tide's 2023 chances (Sporting News, 2023-12-01T22:23:03+00:00)
If Alabama beats Georgia, then the arguments around those other conferences would get heated. Yet Florida State as an unbeaten team would still theoretically
have the drop on the Crimson Tide. So would Texas based on the head-to-head victory. That could heat up quickly knowing Michigan likely will not lose in the Big
Ten.
</item 4>

<item 5>
Can Alabama make College Football Playoff? How Texas, Oregon losses could impact Tide's 2023 chances (Sporting News, 2023-12-01T22:23:03+00:00)
No. 8 Alabama (Saturday, 4 p.m., CBS)

No. 1 Georgia vs. No. 8 Alabama (Saturday, 4 p.m., CBS) ACC: No. 4 Florida State vs. No. 14 Louisville (Saturday, 8 p.m., ABC)

No. 4 Florida State vs. No. 14 Louisville (Saturday, 8 p.m., ABC) Big Ten: No. 2 Michigan vs. vs. No. 16 Iowa (Saturday, 8 p.m., FOX)

In what has become an annual tradition, Alabama coach Nick Saban might have to do some politicking to get the Crimson Tide into the CFP conversation even with a
victory against Georgia.

The Bulldogs are 5.5-point favorites against Alabama in the SEC championship game at Mercedes-Benz Stadium in Atlanta, so all of this might be a moot point. Yet
Alabama does have a path back to the CFP if they knock off the top-ranked team in the country.
</item 5>

<item 6>
College football odds, lines, schedule for Week 6: Texas, Alabama, Notre Dame among favorites in ranked games (CBSSports.com, 2023-10-01T22:41:50+00:00)
Georgia's two SEC victories have both required the Bulldogs to win in comeback fashion -- first at home against South Carolina in Week 3 and then at Auburn in
Week 5. Georgia is still the heavy favorite for its first ranked matchup of the season, but coach Kirby Smart and company shouldn't sleep on the Wildcats.
Kentucky's win against Florida in Week 5 saw running back Ray Davis take off for 280 yards and three touchdowns rushing, a mark that could have been much more
considering Davis eclipsed the 200-yard mark well before halftime.

No. 23 LSU (-6.5) at No. 21 Missouri: While LSU has already gone from a trendy CFP pick to a two-loss team, Mizzou finds itself looking to improve on an
impressive start that already includes a win against defending Big 12 champion and longtime former conference-mate Kansas State in Week 3. LSU is looking to
right the ship on defense after a pair of shaky defensive performances.
</item 6>

<item 7>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
It’s very easy to fathom why the committee couldn’t choose between Alabama and Texas. Alabama is a one-loss SEC champion that beat Georgia on Saturday, ending
the Bulldogs’ 29-game winning streak. Texas, a one-loss Big 12 champion, beat Alabama by 10 points in Tuscaloosa in September.

Many fans were hoping that the SEC would be left out entirely for the first time, but the committee — charged with picking the “best teams” — couldn’t ignore
what the ultra-talented Crimson Tide accomplished. But if Alabama goes, how could the committee leave the team out that beat it?

It couldn’t.

This is probably the path of least resistance. Outside of Florida State fans, the general population will move on convinced that the Playoff semifinals will be
more entertaining with more high-level teams. The best teams, as they say, won out.

The problem with choosing the best is that it’s entirely subjective and ultimately misleading given this is a sport that routinely features unpredictable
results and unforeseen runs.
</item 7>

<item 8>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
The Seminoles were the ones left feeling cheated.

And with that one decision, the committee didn’t just choose teams in a given year. It revealed to the world the ugly truth about college football — this sport
is a beauty contest where decisions on which teams can win the national title are sometimes made as much in a cozy hotel boardroom in Grapevine, Texas, as they
are on the actual field.

The Playoff field is as follows: 1. Michigan, 2. Washington, 3. Texas, 4. Alabama.

Michigan and Washington made it through the season unscathed. Texas lost a nail-biter in its rivalry game to Oklahoma, and the Longhorns, wait for it, beat
Alabama.

We wouldn’t be having this discussion if Florida State’s star quarterback, Jordan Travis, didn’t break his leg two weeks ago. But the Seminoles team that just
beat Louisville 16-6 in the ACC Championship Game was relying on a third-string quarterback. The win was far from impressive.
</item 8>

<item 9>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
ESPN reported that Big Ten coaches and athletic directors encouraged Big Ten commissioner Petitti to act last week, but that resulted in action before the NCAA
investigation concluded.

Do you wonder what the SEC and commissioner Greg Sankey privately think about all this? For the Big Ten, it is an ugly run of bad behavior on and off the field
for a conference that is welcoming four new members next season in Oregon, UCLA, USC and Washington.

To be determined

Michigan

Michigan is 10-0 and on track to meet No. 1 Ohio State for another blockbuster matchup in college football’s best rivalry. On the field, the Wolverines remain
on track for a third straight Big Ten championship and shot at the College Football Playoff.

But this is about more than football.

Will more penalties come from the Big Ten and NCAA as a result of the in-person scouting scandal that has not left the college football consciousness this
month? Will the Harbaugh-Petitti battle lead to an unsettling end for Michigan?
</item 9>

<item 10>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Penn State-Ohio State (5.3), Colorado-Oregon (5.2) and Ohio State-Notre Dame (5.1) make up that list. Michigan-Penn State should join that list on Saturday, but
the intrigue around The Game this year could double all of those games.

Last year's matchup drew an 8.05 with 17.1 million viewers. Michigan won the last two meetings and has a chance to win three in a row in the rivalry for the
first time since 1995-97. Ohio State is No. 1 in the College Football Playoff rankings. Harbaugh (2-5) and Day (1-2) both have losing records in this rivalry
matchup, and the Big Ten East, CFP and perhaps national championship are on the line.

Will this game draw a 10 Nielsen rating and 20 million viewers? It's not out of the question, and there will be enough WWE-like promos leading up to this game
to get both fan-bases frothing.
</item 10>

<item 11>
College football odds, lines, schedule for Week 6: Texas, Alabama, Notre Dame among favorites in ranked games (CBSSports.com, 2023-10-01T22:41:50+00:00)
An eventful first month of the 2023 college football season is in the rearview mirror, and October should provide even more separation between pretenders and
contenders in the ongoing College Football Playoff race. Four AP Top 25 matchups are on deck in Week 6, headlined by the annual Red River Rivalry game between
No. 3 Texas and No. 12 Oklahoma at the Cotton Bowl Stadium in Dallas. It will be the first time the two rivals have matched up undefeated since 2011, both
sitting at 5-0.

Saturday will also mark the first time that top-ranked Georgia has squared off against a ranked opponent this season as the Bulldogs welcome No. 20 Kentucky for
a matchup of 5-0 squads. It's one of two ranked SEC matchups. No. 21 Missouri is also looking to stay undefeated as the Tigers host No. 23 LSU, which has now
lost two games already after opening the year as a playoff contender.
</item 11>

<item 12>
Can Alabama make College Football Playoff? How Texas, Oregon losses could impact Tide's 2023 chances (Sporting News, 2023-12-01T22:23:03+00:00)
Texas is No. 7. Alabama has three victories against ranked teams this season, but none of those were top-10 victories. Georgia would be the signature victory on
the schedule.

Alabama strength of record

According to ESPN, the Crimson Tide rank No. 7 in strength of record. Texas is No. 6 in those rankings. Those are comparable totals, but again, the matchup
against Georgia would carry much more weight on conference championship weekend. It is the chance for an ultimate signature victory.

Will Alabama make College Football Playoff?

Oregon lost. Seeing at least one of Texas or Florida State lose would be helpful for the Crimson Tide. There is the power of the SEC at work, and the emotional
response by the committee to seeing Alabama beat Georgia might be enough on its own. The SEC is the only conference that has put a team in the CFP every single
year.

If Alabama beats Georgia, then the arguments around those other conferences would get heated.
</item 12>

<item 13>
Can Alabama make College Football Playoff? How Texas, Oregon losses could impact Tide's 2023 chances (Sporting News, 2023-12-01T22:23:03+00:00)
MORE: CFP scenarios, from chalk to chaos

Can Alabama still make College Football Playoff?

The Crimson Tide are one of eight Power 5 teams with one loss or less heading into conference championship weekend. No two-loss team has ever made the four-team
College Football Playoff.

Alabama has options with a victory against Georgia, but this would be the preferred scenario for the other four championship games:

Washington beats Oregon in Pac-12 championship

Alabama got this piece in their favor. Washington beat Oregon in the Pac-12 championship on Friday, and that knocks the Ducks into the two-loss pileup and out
of the CFP picture.

Oklahoma State beats Texas in Big 12 championship

This would make life easier in a lot of ways for Alabama, because Texas has a 34-24 head-to-head non-conference victory against the Crimson Tide. The Longhorns
would have two losses at that point, so there would be nothing to discuss.
</item 13>

<item 14>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
This sport’s identity crisis has existed since the inception of the College Football Playoff a decade ago, but never before have we had to come to terms with it
the way we did on Sunday.

That identity crisis? Whether the teams that play for the national championship should be the best or the most deserving. In the nine years before this season,
the best and most deserving seamlessly became one, resulting in cut-and-dried decisions on which teams would make the field.

Advertisement

In the final season of the four-team era — before it expands to 12 in 2024 — the CFP committee was charged with a very difficult decision that was guaranteed to
result in a worthy team feeling cheated. The committee, for the first time, was actually going to have to choose what it values more — the teams that earned it
or the teams that look the best on TV.

Florida State, the most deserving, became the first unbeaten Power 5 conference champion left out of the field. The Seminoles were the ones left feeling
cheated.
</item 14>

<item 15>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
The last time a team was relying on a third-string quarterback heading into the College Football Playoff — Ohio State in the inaugural season of the four-team
field — won the national title.

The difference between those Buckeyes and this Florida State team was that Ohio State won the Big Ten title game that year 59-0. Florida State was in a close
game with Louisville that was, quite frankly, not an enjoyable watch for people who love the excitement of big-time offense. Perception, wrongly, became
reality.

“Florida State is a different team,” CFP committee chair Boo Corrigan said after the field was revealed. “You look at who they are as a team without Jordan
Travis — they are a different team.”

Advertisement

That’s a well-informed opinion that’s probably true. It, however, is not a fact. You could make the case that Florida State is so good that it won a Power 5
conference championship game with a true freshman quarterback.
</item 15>

<item 16>
Can Alabama make College Football Playoff? How Texas, Oregon losses could impact Tide's 2023 chances (Sporting News, 2023-12-01T22:23:03+00:00)
The Longhorns would have two losses at that point, so there would be nothing to discuss.

Iowa beats Michigan in Big Ten championship

While this is the most-unlikely result, it could knock the Big Ten out of the CFP. Alabama is ranked behind No. 6 Ohio State – a one-loss team, but the Crimson
Tide would leap-frog them with a victory against Georgia. The committee also would take an SEC champion over a one-loss Michigan team.

Louisville beats Florida State in ACC championship

Every one-loss team is rooting for the Cardinals to knock off the Seminoles, which would free up one of the four spots in the CFP.

MORE: Bowl projections | Championship games picks

Two Alabama College Football Playoff debates

If the above scenario unfolds, then the Crimson Tide would be in the CFP. Even if Michigan wins, Alabama would have a case with a Florida State loss.

Now, depending on how the other games shake out, these potential head-to-head arguments could happen over the weekend.
</item 16>

<item 17>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
The win was far from impressive.

devastated. heartbroken. In so much disbelief rn, I wish my leg broke earlier in the season so y’all could see this team is much more than the quarterback. I
thought results matter. 13-0 and this roster matches up across any team in those top 4 rankings. I am so sorry. Go Noles! — Jordan Travis (@jordantrav13)
December 3, 2023

The committee, knowing it was going to unjustly break someone’s heart, decided to break Florida State’s. In that room on Saturday night, the committee members
decided the Seminoles weren’t good enough for us.

Advertisement

That’s not what sports are supposed to be about. And with the four-team CFP era ending after this season, fans will be viewing it as a broken system that needed
to be changed rather than the first frontier of the modernization of the sport.
</item 17>

<item 18>
Can Alabama make College Football Playoff? How Texas, Oregon losses could impact Tide's 2023 chances (Sporting News, 2023-12-01T22:23:03+00:00)
Will the Crimson Tide endure a three-year drought in the College Football Playoff?

No. 8 Alabama (11-1) must beat No. 1 Georgia in the SEC championship at 4 p.m. on Saturday on CBS. By that time, the Crimson Tide will know what happened with
No. 7 Texas. Alabama did get help with No. 3 Washington beating No. 5 Oregon in the Pac-12 championship game Friday.

Pac-12: No. 3 Washington 34, No. 5 Oregon 31

No. 3 Washington 34, No. 5 Oregon 31 Big 12: No. 7 Texas vs. No. 18 Oklahoma State (Saturday, 12 p.m., ABC)

No. 7 Texas vs. No. 18 Oklahoma State (Saturday, 12 p.m., ABC) SEC: No. 1 Georgia vs. No. 8 Alabama (Saturday, 4 p.m., CBS)

No.
</item 18>

<item 19>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
In the CFP, Florida State would have gotten second-string quarterback Tate Rodemaker back with a month to prepare for a semifinal game.

Florida State was robbed.

And its head coach didn’t hide his disappointment.

“I am disgusted and infuriated with the committee’s decision today to have what was earned on the field taken away because a small group of people decided they
knew better than the results of the games,” Mike Norvell said in a statement. “What is the point of playing games?”

As difficult as it would have been, the right thing for the committee to do would have been to leave Alabama out. Most of us know in our gut that the Crimson
Tide — the most talented team, on paper, in the sport — are one of the four best teams. Alabama is certainly equipped to win the whole thing.

But Alabama — like peers Georgia and Ohio State, teams with a wealth of raw talent on their rosters — lost a game (at home). Better teams have been left out in
the past than this Alabama team because losses had consequences.
</item 19>

<item 20>
College football odds, lines, schedule for Week 6: Texas, Alabama, Notre Dame among favorites in ranked games (CBSSports.com, 2023-10-01T22:41:50+00:00)
After one month, the Sooners and Longhorns are the only remaining undefeated Big 12 teams and are also the only ranked schools in the conference. Consider that
a dream start for two programs that would love for nothing more than to run the league one more time before heading to the SEC in 2024. While the winner will
emerge as the Big 12's clear front-runner, the playoff implications may be even more pressing. Neither team will be eliminated from that conversation Saturday,
but the road becomes increasingly more difficult for the loser. A two-loss team has never cracked the playoff, so whoever comes up short in Dallas will likely
have to win out to stand a chance.

No. 20 Kentucky at No. 1 Georgia (-15): The two-time reigning national champs are undefeated so far, but the Bulldogs have looked human at times.
</item 20>
=== END ITEM id=888e79f71db597a6 ===
