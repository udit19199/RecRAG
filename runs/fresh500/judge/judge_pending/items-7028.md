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

=== ITEM id=fc0d98cd4624dd8a ===
Gold sentences and facts:
Sentence 0: West Texas Intermediate extended Monday’s drop with a 2.2 per cent fall to $US83.59 a barrel, paring most of the gains made after Hamas’ attack on Israel on October 7.
  Fact 0.0: West Texas Intermediate extended Monday's drop.
  Fact 0.1: West Texas Intermediate fell 2.2 per cent to $US83.59 a barrel.
  Fact 0.2: West Texas Intermediate pared most of the gains made after Hamas' attack on Israel on October 7.
Sentence 1: Ever since October 7, everyone has been discussing and analyzing the question of about the intelligence agencies, and why there was no warning.
  Fact 1.0: Since October 7, everyone has been discussing and analyzing the question about the intelligence agencies.
  Fact 1.1: Since October 7, everyone has been discussing and analyzing why there was no warning.

Retrieved items:
<item 1>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
They’ve given us valuable information that we’ve passed on to the security agencies, about organizations they didn’t necessarily know about, and people backing
them, all in real time. At the same time, they’ve issued alerts to increase vigilance among the US public about terror financing."

On October 18, the US Treasury Department's Office of Foreign Assets Control (OFAC) announced that it had imposed sanctions on 10 key Hamas operatives and
financial facilitators in Gaza and elsewhere including Sudan, Turkey, Algeria, and Qatar. The statement read, "This action targets members managing assets in a
secret Hamas investment portfolio, a Qatar-based financial facilitator with close ties to the Iranian regime, a key Hamas commander, and a Gaza-based virtual
currency exchange and its operator… To date, the Treasury has targeted nearly 1,000 individuals and entities connected to terrorism and terrorist financing by
the Iranian regime and its proxies, including Hamas, Hezbollah, and other Iran-aligned terrorist groups in the region."
</item 1>

<item 2>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
We are in a constant battle against this phenomenon. In recent years, Israeli authorities have designated several currency service providers in Gaza as conduits
facilitating the transfer tens of millions of dollars a year to terrorist organizations in Gaza."

Another way to transfer money is trade. Transferring goods, or inflating their value. For example, only days ago, containers of goods worth hundreds of
thousands of shekels were seized at Ashdod Port, which were destined for Hamas merchants in Nablus and other cities, with the proceeds intended to go on to
finance Hamas operations. Another example is the 23 tons of chocolate bars that were seized in August 2021 in a joint operation by the NBCTF, AMAN, and the Tax
Authority at the Nitzana Border Crossing between Israel and Egypt. It was suspected that the snack bars, destined for Gaza, were purchased with terror financing
funds, with the proceeds from their sales earmarked for Hamas.

Another affair that was uncovered, combined trade and hawala.
</item 2>

<item 3>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
Two weeks into the war, the Israel Money Laundering and Terror Financing Prohibition Authority (IMPA) received secret intelligence information from two European
countries that warned: "A large, well-known organization is raising funds for Hamas through posts on social networks, and fintech company platforms outside
Israel, under the guise of donations to Gaza residents." The information included the name of the organization, its fundraising methods, and the identity of the
entities behind it. Their concern was that, within days, the millions of dollars raised would go directly to the military arm of Hamas. In a swift joint
international action, at IMPA’s request, one of the European countries blocked the organization’s money pipeline by immediately freezing its financial
activities.

"We are talking about a matter of minutes here. From the moment the authorities in Europe received the information, and we requested the money be blocked, with
no court orders or delay, they blocked the transfer of millions of dollars to one of the most active organizations, and from it to Hamas.
</item 3>

<item 4>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
This is a real-time deterrence," reveals IMPA director general Adv. Ilit Ostrovitch-Levi. "And then there was a domino effect. Following this blocking, more
countries began to look around, and blocked funds intended for terror. All this information, which is now shared at an international level, leads to the closing
of more and more Hamas funding pipelines, in real time. With worldwide cooperation, Israel’s security and enforcement authorities are thwarting the transfer of
millions of dollars earmarked for terrorism, every day."

Headed by Ostrovitch-Levi since May 2022, IMPA is an intelligence body that conducts the most complex of international economic investigations, and fights
terror financing routinely. On October 7, Ostrovitch-Levi received a painful reminder of the vital importance of her work. "Already on that Saturday night, with
Israeli under heavy rocket fire, we talked about preparing ourselves for the campaign we’re now entering, the fight against terror financing channels.
</item 4>

<item 5>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
The world can ill-afford another full-fledged war, when economies are already battling high inflation and interest rates, an ongoing Russia-Ukraine war and now,
a slowing China. This is precisely why many countries are trying to restrict any escalation in the ongoing Israel-Hamas conflict. The non-escaltion of the
current hostilities seems to be the base case presumed by the Indian stock market presently, going by the market movement in the last week.

The US treasury secretary also stated that the current conflict is not likely to significantly impact global economic outlook. History too shows that the these
conflicts tend to have limited impact on markets. We studied the history of conflicts between Israel and Hamas, and found that these tend to have limited impact
on global financial markets, across crude oil, US 10-year yields, US equities and market volatility (see charts).

However, as far as trade goes, there may be some impact. In 2022-23, Israel’s share in exports from India stood at 1.87 per cent.
</item 5>

<item 6>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
The hundreds of millions of dollars that Hamas receives have been accumulating for years. We had no possibility of seeing a spike in fundraising towards October
7."

"We understand the west is next"

IMPA is not alone in the fight against terror financing. Three days after the start of the war, Andrea Gacki, Director of the US Treasury Department's Financial
Crimes Enforcement Network (FinCEN) contacted Ostrovitch-Levi to request a meeting. The two met at virtually the same time President Joe Biden met with the
families of the hostages. "She put herself and the entity she heads, one of the most powerful financial intelligence agencies in the world, at our disposal. She
said, 'Whatever you want or need, just say the word'".

Gacki has kept her promise. "Since that day, we’ve received an unprecedented flow of financial intelligence from the US, unlike anything seen before.
</item 6>

<item 7>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
On October 27, OFAC imposed a second round of sanctions on key Hamas-linked officials and financial networks. The statement read, "Today’s action targets
additional assets in Hamas’s investment portfolio and individuals who are facilitating sanctions evasion by Hamas-affiliated companies. The Treasury is also
designating a Hamas official in Iran and members of Iran’s Islamic Revolutionary Guard Corps (IRGC), as well as a Gaza-based entity that has served as a conduit
for illicit Iranian funds to Hamas and Palestinian Islamic Jihad (PIJ)."

The US is not the only one. Europe has also been mobilized in the economic fight against terrorism. "On the third day of the fighting, my colleagues from the
Netherlands and Germany, both veteran heads of their authorities for the prohibition of money laundering, phoned to let me know they wanted to establish an
international task force to assist Israel in the fight against the financing of Hezbollah, Islamic Jihad, and all terrorist organizations and their satellites.
</item 7>

<item 8>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
A massive strike by Israel in Gaza, potentially killing civilians in collateral damage, may attract more of the Middle East countries, including the de-facto
leader Saudi Arabia to raise serious issues against Israel on humanitarian grounds. It will surely slow down the deal between Saudi and Israel that the US was
facilitating. Besides Gaza, clashes have already been ongoing along Israel’s borders with Syria and Lebanon. If Iran gets dragged into the conflict, on account
of claims of funding Hamas, this could embroil the entire Middle East in crisis.

In this scenario, we see a major upward pressure on world inflation, on account of disruption in crude oil and world trade logistics.

Possible disruption in crude and trade logistics

Even before the Hamas attack, Saudi Arabia and Russia further cut oil production, in an already tight supply market. Iran is a big incremental supplier of oil,
contributing 3 per cent to the global supply and any escalation risks taking energy prices higher. For security reasons, Israel has already told Chevron to shut
down its offshore energy platform.
</item 8>

<item 9>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
RELATED ARTICLES Tech experts battle to shut down Gaza financial pipeline

"Overnight, we started receiving hundreds of reports about unusual activity by customers of financial institutions in the State of Israel," she says. Before
October 7, IMPA received about 100 reports a day dealing with terror financing. That number jumped to about 1,000. "There is a 900% increase in reports on
terror financing, and we don't waste time, everything happens very, very quickly. As we receive the information, we simultaneously pass it on to the operational
professionals who locate the money pipelines, and block them. Some information will not necessarily lead to terror financing, but we don’t have time to waste.
Bank CEOs call and draw our attention to the information they convey to us that warrants special attention."

Has information from banks and financial institutions led to blocking the money pipeline for terrorism?

"There was very high-quality intelligence that we passed on to the security agencies. We don't always know the results."
</item 9>

<item 10>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
We don't always know the results."

"Gaza could be more beautiful than Dubai "

The network to block terror financing funds includes many entities, including private citizens. "The world's financial intelligence authorities are now at the
heart of this struggle, and we’re working together to thwart the financing channels that we’ve located. In addition, we’ve been approached by many experts from
the private sector; people with intelligence experience because they’ve worked in these organizations, or have high-tech experience, and have mobilized like
crazy. Israeli entrepreneurs in Silicon Valley have contacted us; they write code, search for information, and give us lots of information. We aggregate and
examine everything."

IMPA is charged with rooting out the sources of funding for terrorism, working together with the National Bureau for Counter Terror Financing of Israel (NBCTF)
in the Ministry of Defense, which is the coordinating body of all activities to thwart terror financing, the Shin Bet, Military Intelligence Directorate (AMAN),
and all other relevant intelligence and security agencies.
</item 10>

<item 11>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
"Many countries felt this had nothing to do with them, that it wasn’t their struggle. The international and US mobilization, the task force we founded, the fact
that the financial sector abroad suddenly wants to accept the Israeli announcements about the terror entities and people involved, receive intelligence from
Israel, and cooperate with us is all only because of October 7. Everyone understands that ‘The West is next’ isn’t an empty statement. This event is the one to
make the countries of the world understand they must fight effectively against terror financing, that they need to block Iran effectively."

IMPA is trying to convey these messages to the member nations of the Financial Action Task Force (FATF), an international body to combat money laundering and
terror financing. "We are working very hard on isolating Iran in matters of terror financing. But it’s still a cash economy and it is very, very difficult to
stop the financing of Hamas, Hezbollah, and Islamic Jihad.
</item 11>

<item 12>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
Billionaire investor Paul Tudor Jones told CNBC the current geopolitical environment was the “most threatening and challenging” he’d ever seen following Hamas’s
attack on Israel over the weekend and predicted the US will enter into a recession early next year. The shekel regained its footing as the central bank duelled
short sellers to contain the market fallout from Israel’s conflict with militant group Hamas. European gas prices jumped, with Finland on high alert as it
suspects a gas pipeline leak in the Baltic Sea was caused by a deliberate act of destruction, fuelling concerns about the safety of Europe’s energy
infrastructure. Base metals sank amid fresh fears over property turmoil in China. Tweet of the day

Quote of the day “This is as strong a level of confidence in the market that we have seen since before COVID,” said The Leasing Agency group managing director
Terence Yeh as the return of international students and a growing number of apartments in inner-city Melbourne provides a shot in the arm for CBD hospitality
businesses.
</item 12>

<item 13>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
India shipped goods around $8billion to Israel. Petroleum products account for 65 per cent of the exports, followed by gems and jewellery (15 per cent) and
electrical machinery (3 per cent). Trade can be adversely impacted if operations at the Israeli ports are disrupted. Fertiliser movement from Israel’s Port of
Ashdod accounts for 3 per cent of global potash supply. Any disruption on this front will also be a dampener.

But, what if the current hostilities turn into a full-scale conflict?

What supports this proposition is the fact that while there have been many conflicts between Israel and Hamas in the past decades, there have been none of this
intensity. With at least 1,200 Israelis killed, this has been the biggest single-day killing of Jews since Holocaust, and Israel opposition is also united in
retaliating. Israel has termed it a ‘War’, formed a war management cabinet with a key opposition member, and vowed to change the look of the ‘Middle East’.
</item 13>

<item 14>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
The second objective, at the same time, is to exact an… pic.twitter.com/MzKs7tfv4M — Benjamin Netanyahu - בנימין נתניהו (@netanyahu) October 7, 2023

Reacting to this, however, a user said that knowing the proficiency of the Mossad he found the idea of a "surprise attack" to be a willing lie.

Well, you got the war you wanted Beni...at what cost of Israeli lives you don't care. Knowing the proficiency of the Mossad I find the idea of a "surprise
attack"to be a willing lie on your side of this. https://t.co/35qRvgBJt2 — timm (@timmainsson) October 7, 2023

Ben Muasya, a journalist, said that Mossad is overrated.
</item 14>

<item 15>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
However, IMPA’s goal, Ostrovitch-Levi explains, is not only to stop the individual raising of funds for terror financing, but the entire interrelated chain,
from the fund-raiser to the transferrer, and on through to the recipient. "We have the ability to build the intelligence scenario, synchronize all the sources
of information received, and delineate the money trail from abroad to Hamas. We’re interested not only in who is running the campaign, the association or
entity, but where the money is coming from, and where it’s going. We need to stop all of the elements in this network."

Ever since October 7, everyone has been discussing and analyzing the question of about the intelligence agencies, and why there was no warning. Where was IMPA
before?

"Hamas collects lots of money all the time, and the security agencies deter money transfers. There was no sudden increase in the raising of billions, and you
must also remember that most of the money is raised globally, not in Israel.
</item 15>

<item 16>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
Dozens of our staff have been called up to reserve duty, in large part managers working regularly in the fight against terror financing."

Since then, most of IMPA’s work has focused on identifying and blocking the terror money pipelines. "We work very reactively - we see a fundraising campaign,
try to deter it, and stop it from happening again. There are no breaks, because they are constantly active. It’s a daily struggle. Our analysts have been
sitting on the social networks from day two of the war, just manually monitoring visible sources of information on these networks to locate fundraising
campaigns for terrorist organizations operating in Gaza."

Three days after the war began, IMPA also issued a call to all global regulated entities for increased vigilance towards terrorism financing campaigns in
response to the ongoing war and state of emergency, and to report all activities that raise suspicion of terror support and terror financing, in an effective
and immediate manner.
</item 16>

<item 17>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
The Australian dollar was US64.20¢ at the close as the US dollar fell for a fifth straight day, its longest losing streak since July. ‘Everybody has one eye on
the Middle East conflict and one eye on what’s happening with bond yields.’ John Praveen, managing director at Paleo Leon The 10-year Treasury yield came off
its 16-year peak, on track for its steepest single-day drop since May, as trading resumed in the US bond market, which had been closed for a holiday on Monday.
Ten-year yields tumbled as much as 18 basis points to 4.62 per cent. Fed swaps currently show about a 60 per cent chance the Fed will stay on hold in December,
compared with 60 per cent odds on another interest rate rise by then, just a week ago. But while oil prices eased after Monday’s rally, investors were still
closely monitoring developments the Middle East.

Israeli air strikes attacked Gaza on Tuesday, razing entire districts in the densely populated and impoverished enclave.
</item 17>

<item 18>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
Another affair that was uncovered, combined trade and hawala. Hamas funds originating in Iran, which were transferred in cash to money changers in Turkey for
transfer to Gaza. At the same time Hamed al-Khachari, a Gazan money changer who worked for Hamas (who was assassinated by Israel in 2019), located Gazan
merchants who imported goods from Turkish companies and owned payment on the goods. They paid cash to Khachari, who transferred the money to Hamas in Gaza.
Meanwhile, the money changers in Turkey received funds from Hamas abroad that were used to pay the Turkish companies.

Hamas is already preparing for "the day after"

Although it has been almost impossible to transfer money and goods to Gaza since October 7, with hawala shuttered, and no trade, Hamas continues to raise funds.
"The situation in Gaza is known, and nothing can be brought in, but fundraising activity continues in Judea and Samaria.
</item 18>

<item 19>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
Truly disturbing acts of terror directed at civilians".

Some of the images coming out of Sderot over the last few hours are reaching degrees of horror that I dont really think I can use words to properly describe.
Truly disturbing acts of terror directed at civilians. — OSINTtechnical (@Osinttechnical) October 7, 2023

Commenting on the coordinated attack, Rania Khalek, a journalist, said that the strategic planning that must have gone into this against "one of the most
high-tech occupation and surveillance systems in the world" will be studied by many. "The Israelis must be totally losing it right now."
</item 19>

<item 20>
Dissecting impact of Israel-Hamas conflict on markets  (Business Line, 2023-10-14T15:20:36+00:00)
For security reasons, Israel has already told Chevron to shut down its offshore energy platform.

The Middle East crisis brings back memories of the Arab oil embargo of 1973, when OPEC cut oil to supporters of Israel. It used to account for 50 per cent of
the oil production back then. Although non-OPEC production has picked up and OPEC contribution is lower at 32 per cent, it is still sizeable to take oil prices
higher. A 10 per cent rise in crude price will result in global inflation being 0.4 percentage points higher next year.

The war may also impact Suez Canal trade, which is a key maritime route between Asia and Europe and accounts for 12 per cent of global trade by value and much
larger by volume; also 5 per cent of world oil trade.

As things stand today, trade may not yet be impacted through the Strait of Hormuz, which lies between Oman and Iran.
</item 20>
=== END ITEM id=fc0d98cd4624dd8a ===

=== ITEM id=636227db53abdea2 ===
Gold sentences and facts:
Sentence 0: If you bet on a player and they don’t play in the game, most sportsbooks void the bet and refund your wager.
  Fact 0.0: If a bettor bets on a player who does not play in the game, most sportsbooks void the bet.
  Fact 0.1: In that case, most sportsbooks refund the bettor's wager.
Sentence 1: These delays may lead to bets being refunded depending on the circumstances and the specific rules of your sportsbook.
  Fact 1.0: Delays may lead to bets being refunded.
  Fact 1.1: Whether bets are refunded depends on the circumstances.
  Fact 1.2: Whether bets are refunded depends on the specific rules of the sportsbook.

Retrieved items:
<item 1>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Betting apps offer real-time updates on all odds, which allows you to react to game flow as it’s happening.

Your MLB betting app can help you track shifting odds and facilitate live betting. Betting apps offer real-time updates on all odds, which allows you to react
to game flow as it’s happening. Bet from within legal states: As long as you are in a state that has legal online sports betting, you can use your app to make
bets, track your account, add or withdraw funds, and more. Remember that you can only place bets when you are in the state lines, but you can access your
account and monitor wagers from anywhere you have internet access.

MLB live betting

The best sports betting apps offer live, in-game betting for Major League Baseball.

Live betting means you can bet on a game in progress, right down to what the next batter will do with the next pitch or what team will win the inning.
</item 1>

<item 2>
The Best NBA Betting Sites and Apps for the 2023-24 Season (Sporting News, 2023-10-02T21:58:37+00:00)
The significant turning point came in 2018 when the US Supreme Court made a pivotal decision. It overturned a longstanding federal law and allowed individual
states the autonomy to determine their own sports betting regulations.

This groundbreaking decision sparked a wave of change. Since that landmark ruling, over 30 states have embraced sports betting, including wagers on the NBA. For
those residing or visiting betting-friendly states, the experience promises fairness and security.

State-regulated online betting platforms are in place, ensuring that bettors receive fair odds. Furthermore, these platforms adhere to strict standards,
ensuring a safe and transparent betting environment for everyone involved.

Related Pages:
</item 2>

<item 3>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Visit the sportsbook’s website via our links. If you haven’t signed up previously, you can claim the best new customer sports betting bonus & promos. While
you’re at the site, download the sportsbook’s betting app for your phone or tablet. Place your bets: You’ll have the option to bet on MLB games either pre-game
or live. You’ll find all of the traditional pre-game bets, like game lines and run totals, and live betting options. Live bets can become more granular, like
the result of the next at-bat.

You’ll have the option to bet on MLB games either pre-game or live. You’ll find all of the traditional pre-game bets, like game lines and run totals, and live
betting options. Live bets can become more granular, like the result of the next at-bat. Keep tabs on odds: Your MLB betting app can help you track shifting
odds and facilitate live betting.
</item 3>

<item 4>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Alongside the standard betting options, MLB enthusiasts can delve into a vast selection of alternate lines and prop bets tailored to the baseball experience.
Moreover, loyal MLB bettors can benefit from the iRush Rewards program.

As they place bets on baseball events, they accumulate points, which can be redeemed for exclusive VIP gifts, MLB event tickets, BetRivers branded merchandise,
and a range of enticing special offers.

How to use an MLB betting app

MLB betting apps make it easy to wager on your favorite teams and players while keeping track of your bankroll, profits, and more. Below, we have a short guide
on how to use a betting app from your favorite sportsbook.

Download the app: Visit the sportsbook’s website via our links. If you haven’t signed up previously, you can claim the best new customer sports betting bonus &
promos. While you’re at the site, download the sportsbook’s betting app for your phone or tablet.

Visit the sportsbook’s website via our links.
</item 4>

<item 5>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Some examples of popular MLB futures odds and proposition bets include:

World Series: You can bet on which team you believe will become the next World Series champion. You’ll find World Series futures odds for these nearly as soon
as the previous World Series comes to an end, and they’ll change based on offseason moves, team news, team performance, and more.

You can bet on which team you believe will become the next World Series champion. You’ll find World Series futures odds for these nearly as soon as the previous
World Series comes to an end, and they’ll change based on offseason moves, team news, team performance, and more. MVP: Wager on the player you believe will take
home the Most Valuable Player award for the season. This bet can be a fun way to keep tabs on certain players throughout the entire season.

Wager on the player you believe will take home the Most Valuable Player award for the season. This bet can be a fun way to keep tabs on certain players
throughout the entire season.
</item 5>

<item 6>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
By doing this research, you’ll find the best odds for the bets you were already planning on making, which means you can maximize your potential return on your
wager.

This can be a time-consuming process, but it also helps you boost your bankroll and give yourself the largest possible profit.

MLB betting rules at online sportsbooks

Every sportsbook has terms and conditions for all bets, MLB included. While those rules may be specific to each sportsbook, there are some general rules that
should apply everywhere.

For example, MLB First 5 Innings bets are usually considered actionable after five innings of play, or 4.5 innings in the case of the home team having the lead.

Another rule many sportsbooks follow for baseball bets is weather-related, such as if a game is suspended due to rain or other weather conditions. These delays
may lead to bets being refunded depending on the circumstances and the specific rules of your sportsbook.

Here are some other rules found at online sportsbooks for MLB betting.

Wagers include extra innings unless specified otherwise.
</item 6>

<item 7>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Pros

The lines don’t usually move as fast as other bet types: Prop bet odds are developed based on game lines and totals at sportsbooks, but prop bet lines tend to
adjust more slowly. Let’s say you’re keeping an eye on the New York Jets vs. the Buffalo Bills, and you see the total shift due to an incoming winter storm.
While many bettors will scramble to get their bet in on the ‘under’ before the lines move too much, it’s a good idea to scope out the prop bets for individual
players. The main lines are shifting, but most of the best sports betting sites don’t have the personnel to keep tabs on every possible player, so you could
find value in an ‘under’ on a quarterback’s passing yards because the lines haven’t caught up yet.

Prop bet odds are developed based on game lines and totals at sportsbooks, but prop bet lines tend to adjust more slowly. Let’s say you’re keeping an eye on the
New York Jets vs.
</item 7>

<item 8>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
This bet can be a fun way to keep tabs on certain players throughout the entire season. Home run leader: Which player do you think will crank out the most
homers during the regular season?

Which player do you think will crank out the most homers during the regular season? Regular-season win totals: Make an over/under wager on a team based on the
number of wins a sportsbook sets for them. Do you think your team will finish over that predicted win total, or will they come in under it?

Every sportsbook offers its own selection of futures and props bets, so shop around to find the sportsbooks that best fit your needs.

How to find the best MLB lines

It stands to reason that bettors always seek the most favorable MLB odds. “Line shopping” involves researching several different sportsbooks to compare odds.

This might involve using an odds feed, like the ones you’ll find here, or by comparing the odds on multiple online sportsbooks or MLB betting apps.
</item 8>

<item 9>
Line Shopping in Sports Betting - How to Find the Best Odds (Sporting News, 2023-11-06T22:21:05+00:00)
That means checking the posted lines and odds for the same bets at different sportsbooks.

You can do this for moneylines, point spreads, totals bets, prop bets, and more. Finding the best line or better odds on any bet is like finding money.

You can shop around using multiple sportsbook apps on your phone or live odds feeds like the one above. Pick a side, then use the drop-down menus and tabs to
find the odds and lines for that bet.

Finally, bet when you see an opportunity at better odds or an improved line compared to the competition.

Line shopping for futures

People tend to bet futures at their favorite online sportsbook. However, shopping for better odds on any future bet is worth your time. Most game lines are
similar at different sportsbooks, but the odds in futures markets can vary significantly.

Sportsbooks sometimes have higher liabilities for specific teams and offer better odds on others to lay that off. Timing is everything.

Get it right, and you can easily take advantage of changes in different futures markets due to liability.
</item 9>

<item 10>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Prop bets are easy to understand and add a twist to most sporting events as you can bet on in-game events not tied to the outcome.

Prop bets are popular throughout the year and are posted for every major sport, but the pinnacle for prop betting is the Super Bowl. It’s the most popular day
of the year for prop bets, which range from the typical to the exotic.

But you don’t have to wait for the Super Bowl to get involved in prop betting. See below for more on props, including the pros, cons, and prop bet examples from
all the major sports.

What is a prop bet?

A prop bet is a “side bet” with a sportsbook on a specific event or statistical accomplishment within the game. These rarely have anything to do with the
outcome of a game itself.

For example, you might bet on:

LeBron James scoring over 20 points in a single game

Dallas Cowboys gaining over 300 receiving yards in a game

Pros and cons of prop bets

Every bet has positives and negatives, and prop bets are no different.
</item 10>

<item 11>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Other prop bets can be focused on the team or even both teams.

See more: Super Bowl prop bets

MLB prop bets

MLB betting sites are no exception when it comes to offering prop bets. Like the other sports, MLB has prop bets focused primarily on individual players and
statistical achievements like home runs, RBI, and strikeouts.

You might bet on an over/under for strikeouts for a starting pitcher in a game or even the number of bases a hitter will reach.

NHL prop bets

NHL betting sites have all of the props you’d expect from one of the major North American sports leagues, such as player assists or a certain player scoring a
goal in a contest.

You will also find bets for shots on goal, team goals in a game, and which team will score first.

MLS prop bets

The demand for Major League Soccer betting has increased as the sport's popularity continues growing nationwide. Prop bets are just one of the many bet types
growing at sportsbooks to keep up with the demand.
</item 11>

<item 12>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
The three main bet types—moneylines, point spreads, and totals—are constant in every major sport, but they don’t offer a lot in the way of variety. Prop bets
do. They can add interest to a game that may seem one-sided in the major markets. Larger sporting events, especially the Super Bowl, offer a massive variety of
bets, ranging from the typical to the exotic and everything in between. They are usually very easy to understand: Prop bets tend to ask a question of the
bettor. Will a specific player hit a home run? Will Team X have over/under 3.5 field goals in a game? Will Team Y give up a powerplay goal? Whatever the
question, prop bets are fairly easy to understand for the newcomer.

Cons

Props are difficult to research: Prop bets are so specific you’d think it would be easier to research them than other bet types, but the reality is that sports
are extremely volatile. You can never truly predict how an athlete or a team will perform.
</item 12>

<item 13>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
You’ll find live betting with top betting sites such as DraftKings, FanDuel, BetMGM, and Caesars.

The key to live betting is using a betting app to make your wagers. Apps allow you to track all of the changes — both on the diamond and in the odds — as they
happen. You won’t find that response time at a brick-and-mortar sportsbook.

Some common MLB in-game betting lines includes:

Next team to score

Run line and moneyline odds

Total runs scored

Winner of the next inning

Player props, such as total hits or strikeouts

Bet on MLB run lines, moneylines, and totals

Three of the most popular bet types for Major League Baseball games are run lines, moneylines, and totals. In case you’re not familiar, let’s explain all three.

A moneyline wager is as straightforward as they come. You’re betting on which team you believe is going to win the game.
</item 13>

<item 14>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Wagers include extra innings unless specified otherwise.

The game must start on the scheduled day (local stadium time) for bets to have action.

The game must go 9 innings or 8½ if the home team is winning for the run line to have action.

On ‘team to score first’ wagers, once a run is scored, the prop will be graded, regardless of how long the game lasts.

Wagers on postseason baseball series are based on the team to win the series, regardless of the number of games involved.

For player props, the player must be in the starting lineup for wagers to have action.

It’s important to read through the rules for baseball betting before placing your MLB bets, and you can find them in the terms and conditions section of your
sportsbook’s website.

Related Pages:
</item 14>

<item 15>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
But if that player is involved in the game even for a single play, then the bet stands.

We recommend reading through the T&Cs before placing any wagers so you’re not caught by surprise if an unexpected event should happen.

Related Pages:
</item 15>

<item 16>
MLB Betting Sites & Apps - The Best Baseball Sportsbooks 2023 (Sporting News, 2023-10-24T22:32:27+00:00)
Beyond these, game props allow bets on specific game events, while player futures bets provide the chance to predict longer-term outcomes like season MVPs or
rookie of the year honors.

Caesars also has a cash-out option that allows you to settle bets early to guarantee a payout (though at a reduced amount).

See more:

Bet365 Sportsbook

One of the world's premier sportsbooks, Bet365, has marked its presence in the US, notably emphasizing its Major League Baseball odds. Now accessible in many
states and expected to grow further, Bet365 posts daily MLB odds boosts. The Bet365 app is perfect for rookie bettors yet also offers customized displays for
seasoned MLB wagering veterans.

A significant highlight is the platform's live-betting feature, allowing real-time bets on MLB games.

See more:

BetRivers Sportsbook

BetRivers stands out for its comprehensive Major League Baseball betting offerings. Bettors are presented with a wealth of stats and insightful tips related to
upcoming games, enhancing the decision-making process.
</item 16>

<item 17>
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
</item 17>

<item 18>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
For the most part, you won’t come across too many exotic prop bets when using US sportsbooks, as many are just not legal bets. However, the largest sporting
events, such as the Super Bowl or March Madness, will find sportsbooks offering up a wider range of prop bets. That’s usually when you’ll find more exotic
props.

Sportsbook rules for prop bets

Before placing any kind of bet, we highly recommend you read the sportsbook’s terms and conditions. There, you will find all the rules for the various bets you
will make.

While most sportsbooks’ rules are similar, there are always small variations in how they handle certain situations that could impact your bets.

One rule that is typically used by most sportsbooks involves player props. If you bet on a player and they don’t play in the game, most sportsbooks void the bet
and refund your wager. But if that player is involved in the game even for a single play, then the bet stands.
</item 18>

<item 19>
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
</item 19>

<item 20>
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
</item 20>
=== END ITEM id=636227db53abdea2 ===

=== ITEM id=ee8fc775f499d74e ===
Gold sentences and facts:
Sentence 0: Wang testified that he heard Bankman-Fried tell another trader that it was okay to continue withdrawing money from the account as long as the amount was less than FTX’s total trading revenue.
  Fact 0.0: Wang testified that he heard Bankman-Fried tell another trader that it was okay to continue withdrawing money from the account
  Fact 0.1: Bankman-Fried said withdrawals were okay as long as the amount was less than FTX's total trading revenue
Sentence 1: Using Caroline Ellison, his on-again off-again girlfriend and the CEO of Alameda, as a front, Bankman-Fried had “secret access” to customer money—both cash and crypto—the government claimed.
  Fact 1.0: Caroline Ellison was Bankman-Fried's on-again off-again girlfriend
  Fact 1.1: Caroline Ellison was the CEO of Alameda
  Fact 1.2: The government claimed Bankman-Fried used Caroline Ellison as a front
  Fact 1.3: The government claimed Bankman-Fried had 'secret access' to customer money
  Fact 1.4: The government claimed the customer money included both cash and crypto
Sentence 2: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 2.0: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence
  Fact 2.1: The defense countered that the FTX founder acted in good faith
  Fact 2.2: The defense countered that the FTX founder never meant to commit fraud or steal
  Fact 2.3: The defense countered that the FTX founder basically got in over his head

Retrieved items:
<item 1>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Bankman-Fried said he worked 12 to 22 hours a day, and took one day off every couple of months. Because FTX had grown so much, he could no longer run both
companies, he said. Bankman-Fried handed the company off to Caroline Ellison and Sam Trabucco, who immediately after being named co-CEO promptly drifted away to
early retirement. (Quiet quitting king!) Bankman-Fried did remain involved in hedging and risk at Alameda, though.

About that $1 billion of revenue in 2021: Bankman-Fried definitely did not know that Singh, his employee, had backdated interest payments to get FTX “over the
line” to $1 billion. See, he’d just asked his employees to check and see if there was any source of funds that was missing to get to $1 billion. This testimony
was especially rambling.

Oh, also that MobileCoin loss? The one Wang said Alameda took to keep off FTX’s balance sheet?
</item 1>

<item 2>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I have been waiting for a juicy cross-examination, as I live for chaos and drama. I am beginning to think I am not going to get one.

Ellison had given, in her direct testimony, fairly damning evidence tying FTX CEO Sam Bankman-Fried to the conspiracy to take FTX customer funds. There were
fake balance sheets, one of which was sent to crypto lender Genesis. After a Genesis representative received the balance sheet, he texted Ellison to tell her
he’d spoken to Bankman-Fried — strongly suggesting that Bankman-Fried was aware of the contents of the fake balance sheet. Not great!

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.
</item 2>

<item 3>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
According to the SEC, FTX was a fraud “from the start,” diverting customers’ funds to Alameda.

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.

“Really just old-fashioned embezzlement.”

What’s left of FTX is now being led by John J. Ray III — you may remember him as the guy who cleaned up Enron and who also said FTX is worse than Enron. Just
before the trial began, the FTX lawyers filed suit against Bankman-Fried’s parents, saying they should give back millions of dollars they got from their kid.
Ray has also referred to Bankman-Fried’s conduct as “really just old-fashioned embezzlement.”
</item 3>

<item 4>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Here are the hits:

Bankman-Fried gave interviews freely — and quickly rose to public prominence in the industry. Though FTX hadn’t been in the business as long as competing
exchanges such as Coinbase, Kraken, or Gemini, Bankman-Fried positioned himself as an important, boyish face for crypto. (At one point, Bankman-Fried told a
colleague at FTX that “I honestly think it’s negative EV [this may mean “expected value,” as in poker] for me to cut my hair. I think it’s important for people
to think I look crazy.”)

Because he was so successful at this kind of public relations, his fall from grace was another mark against an industry that was already roiled by bankruptcies
and scandals. Some additional trouble for the crypto industry is likely to come from one crucial element of the fraud trial — the part where the government must
prove intent.

The first part of proving the government’s case is pretty simple and a little boring: prosecutors must show that certain transactions took place.
</item 4>

<item 5>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
Using the effectively unlimited funds “allowed us to make profitable trades we couldn’t have made otherwise”

Bankman-Fried didn’t grant Ellison equity, even though she asked; he told her it would be too complicated. Instead, she got a $200,000 salary, even as CEO, and
bonuses twice a year, which ranged from $100,000 to $20 million.

Initially, Alameda and FTX were “very integrated,” Ellison said. They were run by the same team, from the same office. And when Alameda was scrounging for
funds, Bankman-Fried told Ellison that FTX would be a good source of capital. The $65 billion line of credit Alameda Research had meant that it did not have to
post collateral. There was no contract and no written terms, she testified. It also wasn’t visible to FTX’s auditors — she’d raised the question with
Bankman-Fried, and he told her not to worry about it.
</item 5>

<item 6>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
If it seems like his peer group supported him, or worse, fawned over him, that’s a real problem for the industry’s reputation.”

After FTX declared bankruptcy, Bankman-Fried went on an extensive media tour, doing interviews with The New York Times’ Andrew Ross Sorkin and Good Morning
America. Even under house arrest, he did interviews, including with The New Yorker. Bankman-Fried seemed to think that if he just explained things, everyone
would understand that what he did was a mistake, not a crime.
</item 6>

<item 7>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
Oh, but he was testifying to Congress about keeping customer funds safe.

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.

Who was making decisions to spend $8 billion of customer funds? Bankman-Fried couldn’t recall knowing anything about it. Were there rules or requirements for
how money borrowed from FTX would be returned? Were there rules for risk management? “I was concerned with overall risk management,” Bankman-Fried said.

But it was the testimony about June 2022 that resonated the most to me. Didn’t Bankman-Fried ask what “fiat@ftx” was? He did.
</item 7>

<item 8>
Sam Bankman-Fried was a terrible boyfriend (The Verge, 2023-10-10T23:50:21+00:00)
FTX was a fraud “from the start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of
customer funds.” Follow along for all the latest news and regular updates from the trial.

The day started off promisingly for the defense as it cross-examined Gary Wang, the chief technology officer of FTX and co-owner of both FTX and Alameda.
Christian Everdell, one of Bankman-Fried’s defense attorneys, couldn’t undo the damage of last week’s code review. But he managed to shake the rust off long
enough to make Wang sound less reliable, drowning the jury in confusing technicalities.

Last week, Wang testified that Alameda got access to a special credit line and an option to take its balance into the negative without triggering liquidation —
something he alleged other accounts at FTX didn’t get. Everdell tried to undermine this claim by talking about the spot margin program, which let users lend
each other assets for margin trading.
</item 8>

<item 9>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
We have some inkling of what the government will be arguing thanks to the filings prosecutors are making in this case. They argue that Bankman-Fried lied about
consumer protection and that Bankman-Fried’s statements that FTX was “avoiding or managing conflicts of interest” and that “as a general principle FTX
segregates customer assets from its own assets across our platforms” were lies, in a superseding indictment filed August 14th.

The indictment also says that there were special features in FTX’s code that “permitted Alameda to spend and withdraw unlimited amounts of money from FTX,”
which were created at Bankman-Fried’s direction. That effectively exempted Alameda from the kinds of risk management other customers faced. At the same time,
the government alleges, “Bankman-Fried publicly and repeatedly asserted that Alameda did not have privileged access to FTX.”
</item 9>

<item 10>
The jury finally hears from Sam Bankman-Fried (The Verge, 2023-10-28T00:12:41+00:00)
Perhaps you are wondering, was the jury also there? Reader, it was.

Bankman-Fried denied he knew about the effectively infinite line of credit Alameda Research received from FTX. This argument was peculiar; essentially my
take-away was that the CEO of a financial company simply didn’t pay attention to finances.

FTX couldn’t get bank accounts right away. Bankman-Fried anticipated it would take a year or two. Rather than wait, he decided to use Alameda as the “payment
provider” for bank transfers. “My understanding at the time was that there were teams managing the process,” he said. “At the time, I wasn’t entirely sure what
was happening.”

Well, sure, understandable! He’s an introvert!

Bankman-Fried definitely did not know that Singh, his employee, had backdated interest payments to get FTX “over the line” to $1 billion

In 2021, FTX was growing to millions of users, with $1 billion of revenue.
</item 10>
=== END ITEM id=ee8fc775f499d74e ===
