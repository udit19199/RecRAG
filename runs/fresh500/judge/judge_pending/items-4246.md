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

This file has 2 items.

=== ITEM id=04cb2844aaa4a632 ===
Gold sentences and facts:
Sentence 0: LAST WEEK: Purdy's been a find ever since the 49ers put him on the field but last week he executed their offense flawlessly.
  Fact 0.0: Purdy has been a find ever since the 49ers put him on the field.
  Fact 0.1: Last week, Purdy executed the 49ers' offense flawlessly.
Sentence 1: That's four touchdowns for Purdy alone, and San Francisco is pouring it all on the Cowboys.
  Fact 1.0: Purdy alone accounts for four touchdowns.
  Fact 1.1: San Francisco is pouring it all on the Cowboys.
Sentence 2: However, Purdy's been at his worst when pressured (like most quarterbacks), completing 50% of his throws for 6.7 yards per attempt with a gaudy 15.9% off-target rate.
  Fact 2.0: Purdy has been at his worst when pressured.
  Fact 2.1: Purdy's being at his worst when pressured is like most quarterbacks.
  Fact 2.2: When pressured, Purdy completes 50% of his throws.
  Fact 2.3: When pressured, Purdy averages 6.7 yards per attempt.
  Fact 2.4: When pressured, Purdy has a 15.9% off-target rate, which is gaudy.

Retrieved items:
<item 1>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
Only Joshua Dobbs, who ran for 55 yards, has scored double-digit Fantasy points against the Niners (18 points). Not that the Cowboys have been tested much --
Daniel Jones, Zach Wilson and the Patriots QBs are the other guys they've man-handled.

O-LINE: San Francisco has allowed a pass rush pressure on 36.4% of their snaps, which sounds like a lot but it's just a shade worse than league average. That
number is weighted by the Giants' decision to blitz on 84.6% of Purdy's dropbacks in Week 2, creating an inflated pass rush pressure rate. Despite the Giants'
efforts, Purdy still threw for 310 yards and two touchdowns in a game he didn't have Brandon Aiyuk in.

COWBOYS: Have become one of the most aggressive defenses in the league, ranking third from the bottom in zone coverage snaps.
</item 1>

<item 2>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Then Prescott HAD to throw deep to try and climb back into the game and got sloppy on two of his interceptions (a third bounced off of Michael Gallup's hands).
He didn't even play the last 12 minutes of the game and the Cowboys got blown out.

THIS SEASON: Prescott's completion rate is fine (69.4%) and his off-target rate is low (8.1%). So what's the problem? Prescott's ADOT is 6.5, ranking 28th among
33 qualifying quarterbacks. He's actually second-to-last in pass attempts of 10-plus Air Yards; only Daniel Jones has thrown fewer. And the scary part is that
his ADOT was over a yard lower (5.4) going into last week's game, so the Cowboys tried to let him air it out and the plan completely backfired.
</item 2>

<item 3>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
11:00 p.m. INTERCEPTION — So much for that. Oren Burks gets the 49ers' third interception of the night as Prescott continues to struggle against this San
Francisco defense.

10:59 p.m. — The Cowboys are moving the ball now, when it's a bit too late. Tony Pollard rips off a 26-yard run to finally break through.

49ers 42, Cowboys 10

10:53 p.m. TOUCHDOWN — And just like that, Jordan Mason runs in for another 49ers touchdown! This is ugly on all levels for the Cowboys, and Leighton Vander
Esch is now down as well. 42-10, 49ers.

10:52 p.m. INTERCEPTION — Fred Warner now has a sack, forced fumble and an interception tonight. A pass from Prescott is deflected into his hands, and the 49ers
have another instant scoring opportunity.
</item 3>

<item 4>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
The Cowboys' offense looked very much like it did in last season's playoff exit -- uncomfortable and out of sorts. Dallas was sluggish through the first half of
the game, and the night unraveled quickly when Dak Prescott threw three interceptions in the second half. It got out of hand so quickly that Sam Darnold entered
the game for the 49ers with more than 12 minutes remaining.

For Prescott and the Cowboys, questions about whether they can get over the hump against the class of the NFC will persist. While their wins have been dominant,
Dallas already sits two games behind the Eagles in the NFC East.

The 49ers are rolling right along, with all of their major offensive weapons now healthy and the defense living up to its billing as well. San Francisco, now
5-0, doesn't face a team with a winning record until Week 10, though the Browns, Vikings and Bengals are far from automatic wins for Kyle Shanahan's team.
</item 4>

<item 5>
Christmas Day preview: 49ers, Ravens square off in potential Super Bowl sneak peek (Yardbarker, 2023-12-24T23:34:39+00:00)
The 23-year-old ranks first in the NFL in QBR (76) and touchdown passes (29) while ranking third in passing yards (3,795), all of which are especially
impressive considering he's coming off offseason elbow surgery.

Jackson might not be posting the ridiculous numbers he did during his 2019 MVP campaign, but the adjustment in his play style in his first season under OC Todd
Monken has led to sustainable, winning football. Nevertheless, Baltimore needs an upset win for Jackson to capture another MVP Award, as he has thrown for 3,105
yards and 17 touchdowns while adding 741 yards on the ground with five scores this season.

49ers RB Christian McCaffrey: If Purdy wasn't playing at such a high level — and the MVP wasn't a quarterback-driven award — it'd be difficult to argue against
McCaffrey taking home the honors.
</item 5>

<item 6>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
He's been so consistent and the 49ers are so loaded, but this is just one of those rare matchups where there's too much downside to buy into Purdy. After
ranking him high early in the week I've moved him behind Anthony Richardson, Jordan Love and Trevor Lawrence, but still ahead of Joe Burrow, Dak Prescott and
Daniel Jones.

LAST WEEK: Purdy's been a find ever since the 49ers put him on the field but last week he executed their offense flawlessly. Seriously -- he missed on one
throw. And for the second time this season, Purdy threw a pass that was ruled a lateral for a touchdown, robbing his Fantasy managers of precious points. Of
course, it helped that he played Arizona, a defense that has taken a step back in pressuring quarterbacks.
</item 6>

<item 7>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Was the benefactor of Dak Prescott taking what the Patriots defense gave him, mostly utilizing Ferguson as a short-area target to fire the ball to
when the pressure was quick off the snap. But there were a couple of throws where Prescott read the defense well and found Ferguson for pretty good gains. All
told Ferguson led the Cowboys with seven targets and seven catches for 77 yards in three quarters of work.

THIS WEEK: The 49ers figure to unleash its pass rush on Prescott with zone coverage behind it, which only makes sense given how Prescott has handled the pass
rush pressure this year. It should mean more short throws for Ferguson.

49ERS: Are tops in football in catch rate allowed to tight ends (48.6%) and YAC/reception allowed (1.29 yards). They're also top-five in yards per catch (7.1).
</item 7>

<item 8>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• San Francisco 49ers: What do they have in Purdy?

What I think: Let’s start with what the 49ers do not have in Purdy. They do not have an AFC North-certified, weatherproof Ben Roethlisberger clone able to
overpower the elements, break away from defensive linemen and thrive in the conditions Purdy faced against Cleveland. What they do have is a good, young
quarterback well-suited to run Kyle Shanahan’s offense at a high level by making quick decisions when given time to find open receivers.

Exec comment: “The 49ers knew they needed a good quarterback to win the Super Bowl, and they knew they could help Purdy be that. Give him a great receiving
tight end, two good receivers and a great halfback who fits the system, and they’ll get someone open on every pass play. But then Deebo Samuel gets hurt,
Christian McCaffrey gets hurt, and now we don’t have as many guys open.
</item 8>

<item 9>
Cowboys vs. 49ers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-08T22:47:03+00:00)
Jerry Jones said earlier in the week that Sunday night's game would show him how the Cowboys stack up against the NFL's best.

The answer? Not very well.

Everything that could go wrong for Dallas on Sunday did go wrong, in a game that confirmed a 49ers team that ended the Cowboys' season in each of the last two
years remains a level above its NFC counterpart.

The 49ers carved up Dallas' defense on the opening drive, and that was a sign of what was to come. Brock Purdy threw four touchdowns in the 42-10 rout,
including three to George Kittle. Christian McCaffrey scored a touchdown for a 14th consecutive game as all of San Francisco's offensive weapons got involved.

MORE: Comparing stats for NFC stars Nick Bosa, Micah Parsons

Defensively, the 49ers were relentless. Nobody had a larger impact than Fred Warner, who finished the night with an interception, sack and forced fumble in a
swarming performance.
</item 9>

<item 10>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Brissett didn't throw downfield as much as Walker, contributing to a higher ADOT for Walker, but not by much (8.8 to 8.3). Both quarterbacks were right around
6.5 yards per pass attempt.

49ERS: Oh yeah, the matchup isn't great. No team allows fewer yards per catch to wideouts than the Niners (9.7), and they're thrown at a ton by offenses that
have to play from behind. Only three receivers -- Puka Nacua (20 targets), Marquise Brown (10 targets) and Michael Wilson (two touchdowns) have had more than 15
PPR points against them. And only one other receiver -- Tutu Atwell (nine target) -- had more than 12 PPR points.
</item 10>
=== END ITEM id=04cb2844aaa4a632 ===

=== ITEM id=8d4cce643a5a0d6b ===
Gold sentences and facts:
Sentence 0: Hasbro’s Jenga: Super Mario Edition is selling for $14.99 ($7 off) at Amazon.
  Fact 0.0: Hasbro's Jenga: Super Mario Edition is selling for $14.99.
  Fact 0.1: Hasbro's Jenga: Super Mario Edition is $7 off.
  Fact 0.2: Hasbro's Jenga: Super Mario Edition is sold at Amazon.
Sentence 1: On sale for just $16 on Amazon, a 36 percent savings, it has two waterproof outlets that work with Alexa and Google Home.
  Fact 1.0: The item is on sale for just $16 on Amazon.
  Fact 1.1: The sale is a 36 percent savings.
  Fact 1.2: The item has two waterproof outlets.
  Fact 1.3: The outlets work with Alexa.
  Fact 1.4: The outlets work with Google Home.

Retrieved items:
<item 1>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$30 at Amazon (physical)

Mario + Rabbids Sparks of Hope $ 30 $ 60 50 % off $ 30 $ 30 $ 60 50 % off Mario + Rabbids Sparks of Hope is an excellent turn-based strategy game that pairs
classic Mario characters with the chaotic Rabbids for an encore performance. $30 at Amazon

Mario Golf: Super Rush on the Switch is selling for $39.99 ($20 off) in either physical cartridge or digital form at Amazon.

on the Switch is selling for $39.99 ($20 off) in either physical cartridge or digital form at Amazon. Super Mario Maker 2 for the Nintendo Switch is also $39.99
($20 off) at Amazon for the physical or digital versions. Enjoy some of the most punishing Mario levels in existence (care of the vibrant community’s
user-created stages) for the lowest price around.
</item 1>

<item 2>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $79.90+ Amazon Walmart BuddyPhones

The Super Mario Bros. Movie – Van Playset It’s been a big year for Mario. Nintendo’s lovable Italian has a new movie and a new Nintendo Switch game in Super
Mario Bros. Wonder. If the tykes still can’t get enough of everyone’s favorite plumber, however, then the Super Mario Bros. Movie Van Playset may scratch that
itch — that is, until it’s time to rewatch the movie for the 100th time.

Price: $9.99+ Amazon Walmart GameStop

Kindle Kids (2022) The latest Kindle Kids offers young readers a sharp 6.2-inch display with adjustable front lighting, USB-C charging, and a battery that can
last for weeks on a single charge. The best part of Amazon’s kid-ified ebook reader, however, is that it’s ad-free and comes with a two-year warranty against
accidental damage, not to mention access to a ton of age-appropriate content.
</item 2>

<item 3>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It streams in 4K, supports HDR color, and is compatible with Alexa.

Games and gaming accessories

Mass Effect Legendary Edition $ 12 $ 60 80 % off $ 12 $ 12 $ 60 80 % off A compilation of the first three Mass Effect games repackaged and optimized for 4K with
reduced load times, improved performance, and various gameplay tweaks. $12 at Amazon (Steam code)

Samsung Evo Select microSD card (512GB) $ 25 $ 35 29 % off $ 25 $ 25 $ 35 29 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $25 at Amazon

Staff favorites and miscellaneous tech

ChomChom pet hair remover $ 20 $ 32 38 % off $ 20 $ 20 $ 32 38 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 3>

<item 4>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It doesn’t have Matter or energy monitoring, but that’s alright at this price. $18 at Amazon (two-pack, with on-page coupon)

Amazon Smart Plug $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Amazon’s apt-titled Smart Plug doesn’t require a hub and lets you add Alexa functionality to any
outlet, allowing you to control a range of devices with just your voice. $15 at Amazon$15 at Best Buy

Amazon Echo Glow $ 17 $ 30 43 % off $ 17 $ 17 $ 30 43 % off The Amazon Echo Glow is a multicolored smart lamp for children, one that can cycle through colors
and function as an Alexa-enabled sleep timer if needed. $17 at Amazon

TP-Link’s RE315 Wi-Fi extender is on sale for just $24.99 ($25 off), matching its best price to date.
</item 4>

<item 5>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Yes, but its hydrating powers are well known. If you’ve got a skincare aficionado in your life, trust me, they’ll thank you.

is viral all over skincare TikTok and discounted to a mere $13.99. Is it a lil’ icky? Yes, but its hydrating powers are well known. If you’ve got a skincare
aficionado in your life, trust me, they’ll thank you. Hasbro’s Jenga: Super Mario Edition is selling for $14.99 ($7 off) at Amazon. The unique twist on the
classic block building game has you trying to scale the tower as Mario, Luigi, Peach, and Toad to defeat Bowser.

Verge merch Black Friday sale $ 21 $ 30 30 % off $ 21 $ 21 $ 30 30 % off Our merch store is running a Black Friday / Cyber Monday sale with 30 percent discounts
on all shirt designs, 40 percent off on mugs, and more.
</item 5>

<item 6>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Smash Bros. Ultimate was released way back in 2018, so it's hard to call this an amazing deal, but the game remains one of the console's best and still
typically retails between $50 and $60 on its own. The Switch Online sub, meanwhile, goes for $8. If you're late to the Switch bandwagon, you could do much worse
for a free pack-in game — but keep in mind that Nintendo is expected to unveil its next console at some point in 2024.

Backbone One

Photo by Mat Smith / Engadget Backbone One $70 $100 Save $30 Both the USB-C and Lightning versions of this recommended mobile game controller are 30 percent off
for Black Friday. For the former, that's an all-time low. $70 at Amazon

The Backbone One mobile game controller is down to $70 at Amazon, Target, Backbone's online store and other retailers. That's a $30 discount.
</item 6>

<item 7>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Tile Slim (2022 version) $ 20 $ 35 43 % off $ 20 $ 20 $ 35 43 % off The Tile Slim is as thin as two credit cards, allowing you to stash the simple Bluetooth
tracker in your wallet, passport holder, or luggage. It also features a 250-foot range and, more importantly, compatibility with both Android and iOS devices.
$20 at Amazon$25 at Best Buy

Smart home tech

Meross Smart Wi-Fi Plug Mini (MSS110) $ 18 $ 23 22 % off $ 18 $ 18 $ 23 22 % off With solid performance and support for all of the major smart home platforms,
this affordable Wi-Fi smart plug gives you the basics you need to control non-smart devices for less. It doesn’t have Matter or energy monitoring, but that’s
alright at this price.
</item 7>

<item 8>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
Read Mashable's review of the Xbox Series X.

More gaming deals

Nintendo Switch

PlayStation

Xbox

PC gaming

VR gaming

Meta Quest 2 (128GB) — $249 $299.99 (save $50.99) + free $50 Meta Quest Store credit

Other gaming deals

Speaker and soundbar deals

Why we like it

The older version of our favorite portable Bluetooth speaker is decently loud for its compact size, IPX7-rated for waterproofing, and capable of charging other
devices via USB (hence its name) — it's ideal for traveling. It usually retails for $179.95 on the JBL website, meaning Walmart's $89 Black Friday price is an
even better deal than advertised.
</item 8>

<item 9>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Love Letter is on sale at Amazon for $6.29 (around $9 off). The fairly simple card game for two to six players is easy to get into and acts as a great intro to
more elaborate tabletop games.

Govee 100ft Smart LED Strip Lights $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Govee’s basic 100ft LED smart light strip comes with 64 preset scenes so you can
create different vibes based on your emotions, holidays, nature, and more. It also offers various music modes and connects to your phone via Bluetooth or the
Govee Home app. $15 at Amazon

Tekton Everybit Tech Rescue Kit $ 22 $ 29 24 % off $ 22 $ 22 $ 29 24 % off A 46-piece screwdriver kit that can help you repair practically any tech device out
there.
</item 9>

<item 10>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 10>
=== END ITEM id=8d4cce643a5a0d6b ===
