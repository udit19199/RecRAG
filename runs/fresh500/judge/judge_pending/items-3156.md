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

=== ITEM id=b3619a8709df8325 ===
Gold sentences and facts:
Sentence 0: For now, Griffais explained, it's important to Valve that developers don't need to "split their attention" between different performance targets.
  Fact 0.0: Griffais explained that it's important to Valve that developers don't need to 'split their attention' between different performance targets.
Sentence 1: The Steam Deck OLED will go on sale on November 16th at 1pm ET, and Valve has units ready to ship that same day.
  Fact 1.0: The Steam Deck OLED will go on sale on November 16th at 1pm ET.
  Fact 1.1: Valve has units ready to ship on November 16th.

Retrieved items:
<item 1>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
“A small subset of teams are good to go for the next 10 years, but others have these peaks and valleys, and we were somewhere in between,” Krankel said. “We
weren't in danger of anything going sideways. But we were at a spot where we're like, it would be cool to tether to somebody who has a similar vision, and
somebody that we could work with that would like, de-risk us.”

Netflix

This is the short-term benefit of being bought by a larger company, but there are downsides to relinquishing independence. Having a corporate overseer can
result in rigid production timelines, hindering a studio’s ability to pivot, and despite all of the promises otherwise, developers may be forced to adhere to a
specific tone, vibe or game-development structure. Owned studios are held accountable by people outside of the actual development of a game, and the bigger the
company, the further away its bosses are from the creative process.

The most extreme negative outcomes for an acquired indie studio are, of course, layoffs and closures.
</item 1>

<item 2>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
(Parts will once again be sold through iFixit.) However, I did enjoy the new power supply, with its faster charging (45 minutes gets you from 20% to 80%) and
2.5-meter cable that stretches the length of my couch.

One small, charming detail: The carrying case now has a tinier carrying case within it. If you want to be extra cautious, stick to the original bulky case. But
if you need to toss the Steam Deck in your backpack for a day trip? Go with the slim case that has funny little thumbstick nipples!

All of the tweaks, large and small, amount to a perfect handheld — made better by the price, which remains the same as the original Steam Deck available today,
just that the OLED will come with more stuff.
</item 2>

<item 3>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Email (required) Sign up By submitting your email, you agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy
and Terms of Service apply.
</item 3>

<item 4>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This wasn’t the only layoff round of the year. Unity lowered its headcount three times in 2023, affecting about 900 jobs. In its quarterly financial results in
November, Unity reported a yearly revenue increase of 69 percent and it told investors, “We continued to manage costs well.”

Sony cut 100 jobs at Bungie, a company it bought for $3.6 billion in 2022. According to developers that are still there, Sony executives are attempting to use
this upheaval to wrest more control of the studio from Bungie founders and leaders.

Epic Games fired roughly 830 people this year, or 16 percent of its staff. This included significant job cuts at Mediatonic, the studio behind Fall Guys that
Epic purchased in 2021.

Mediatonic

“For a while now, we've been spending way more money than we earn,” CEO Tim Sweeney wrote about the layoffs.
</item 4>

<item 5>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Engadget

Hades is my most-played game on the original Steam Deck, so I used that to test out Valve’s battery life claims. Though it doesn’t support HDR, a game like
Hades pops on the OLED, and its animations look more fluid than on the LCD version. The OLED lasted four hours and 23 minutes before dying. With the same
settings (800p with a 60 fps cap and similar brightness) the original model died after two hours and 42 minutes. That’s a 62 percent improvement, surpassing
Valve’s own estimates, though batteries degrade and I’ve had my LCD Steam Deck since the device’s launch in early 2022. In a stress test that involved playing
Elden Ring with everything maxed out, the OLED battery lasted two hours and 20 minutes, about 40 percent longer than the original.

Playing the Steam Decks back-to-back highlighted another significant quality-of-life improvement: heat management.
</item 5>

<item 6>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
The triangle computer shader makes processing complex geometrical images more efficient. That, in turn, allows for higher-quality graphics and more scene
detail.

The results are impressive. I’ve been spending a bit of time with the Soulslike title, Lies of P. It’s basically Pinocchio with more swords. It’s of a small –
but increasing – number of day-and-date releases for macOS. A couple of years ago, it would have been inconceivable for the operating system to get the game the
same day as PS5, Xbox Series X/S and Windows. That said, the macOS gaming library still has a long way to go.

Indeed, the gameplay was smooth and detailed – something that also would have seemed impossible not all that long ago. Sony’s PS5 DualShock controller connects
seamlessly and makes for a fun portable gaming experience.

One thing I noticed during last week’s presentation is that Apple is leaning less heavily on Intel comparisons.
</item 6>

<item 7>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Like everything else in the Flower Kingdom, a few enemies shift and change in bizarre ways when the Wonder Flower is activated, like Hoppo, the bouncy, round
hippo equivalent that grows in size to create chaos in one of Super Mario Bros. Wonder’s many mesmerizing levels.

All of this weirdness, combined with Nintendo’s platforming expertise, makes Super Mario Bros. Wonder an entrancing romp alone, with friends, or with strangers
online. This is the freshest Mario has felt in decades, and it bodes well for the iconic plumber’s 2D future. —N. Carpenter

3. Alan Wake 2

Developer: Remedy Entertainment

Where to play: PlayStation 5, Windows PC, and Xbox Series X

There’s a body in the forest with a hole in its chest. The forest, like the body, is also missing its heart, and a woman must find both. In each, there are
pages. This is a story, broken into pieces, we learn.
</item 7>

<item 8>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The OLED screen makes for a fancier Steam Deck, but it’s the battery life (and some tweaks throughout the design to carve out more of it) that lets Valve’s new
handheld truly deliver on its promise of a portable gaming PC.

All the tiny, delightful improvements of Steam Deck OLED

Since the original Steam Deck launched, Valve has been improving the hardware through updates — its team estimates around 300 to date. That will continue with
both the Steam Deck OLED and the original Steam Deck, the latter of which will get a fresh BIOS update to align itself with some of the former’s upgrades. The
original device will see some battery life improvement; just don’t expect the OLED model’s jump of 30-50%.

Some changes — even smallish ones — demand new hardware. And so, alongside the big improvements, Valve has made a gaggle of minor physical upgrades with its new
iteration.
</item 8>

<item 9>
14 Best Deals: TVs, Keyboards, Mice, Chargers, and Earbuds (Wired, 2023-10-19T15:56:15+00:00)
It's light, comfortable for a wide variety of hand sizes and shapes, and features a couple of extra buttons without becoming cluttered. It is designed with
esports professionals in mind, meaning it has nice, clicky buttons, hyper-fast response time, and solid wireless connectivity even around 10 feet away from the
receiver.

This gaming mouse has a comfortable chassis; extra thumb buttons; and, perhaps most importantly, a modest price. Even when it's not on sale, it's one of our
more affordable picks, and this deal just makes it even more accessible.

Other Tech Deals

Anker Prime Photograph: Anker

Anker is kicking off its Black Friday sale early with discounts and a buy-one-get-another-50-percent-off promotion. Make sure you use the listed code to snag
the discounted price for each product. We generally like most Anker gear, but standouts include the Anker Prime power bank and the Anker Nano Power Bank.
Anker's tiny 511 30-watt charger is also excellent.
</item 9>

<item 10>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
When you watch videos of it in motion, it simply makes you want to play it, to feel that movement, that motion, for yourself.

This isn’t just because the series’ energetic action is unique, but because you decide exactly how your robot feels: how quickly its missiles get a lock, how
fast its generator recharges, how far you boost when you swing your laser sword. Swapping components around as you scrutinize competing weight and power
requirements is an engaging puzzle all its own. You become intimately familiar with a screen-filling spreadsheet of stats because all of those numbers add up to
something that feels real. Tactile. Earned.

Because nothing else feels like Armored Core. —CA

Related Armored Core 6 brings mecha to the masses

9. Jusant

Developer: Don’t Nod

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Boulderers, or rock climbers who don’t use safety gear but also don’t ascend very high, have a word for the routes they climb: problems.
</item 10>

<item 11>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
Other companies with unions established in the past two years include Avalanche Studios, Anemone Hug, CD Projekt RED, Experis Game Solutions, Keywords Studios,
Sega of America, Tender Claws and Workinman Interactive.
</item 11>

<item 12>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
In early 2022, Valve released my favorite video game console. But even I had some gripes. With the Steam Deck, I could — for the first time — play the bulk of
my sprawling collection of video games wherever I’d like. But I tended to bundle it with a huge portable power supply. I also couldn’t quite shirk how much
better games looked on our family’s OLED TV.

And yet, for me, an adult with limited time to play video games alone in a quiet room, nothing could beat the Steam Deck’s freedom. Barring the occasional
diversion, Valve’s handheld PC had served as my preferred gaming option ever since I published our review. Then, last week, the Steam Deck OLED arrived. It’s as
if the Steam Deck team collected a laundry list of complaints about the original, then responded to all of them one by one.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences.
</item 12>

<item 13>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
In the vein of Event Horizon, Sunshine, and Alien, Dead Space was a paragon for sci-fi horror in a confined and claustrophobic setting. Its remake has brought
that same vision to gorgeous new life, bringing quality-of-life changes and underappreciated updates (it has made several previously useless weapons into viable
tools in protagonist Isaac Clarke’s arsenal), making it hard to imagine ever going back to Visceral Games’ phenomenal original. —M. Mahardy

Related The Dead Space remake changes all the right things

13. Octopath Traveler 2

Developers: Square Enix, Acquire

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, and Windows PC

The first Octopath Traveler was one of those games that was as enjoyable to play as it was painful: enjoyable because so much of it kicked ass, but painful
because so much of it dragged the positive aspects down. In other words, it stood on the precipice of excellence, but couldn’t quite cross the line.
</item 13>

<item 14>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
This speaks to its comfort and value, and that Microsoft has released enough colors to satisfy varying tastes in design. It also helps that it’s usually around
$50 (depending on the color), and that it just works with most PC games. Regardless of the Windows PC game client, there are no extra steps for setting it up.

This controller is a refined version of Microsoft’s Xbox One wireless model, with added texture around its grips, plus a capture button in the middle. It can,
of course, connect to Xbox consoles, and to PCs that have Bluetooth. One universally positive change from the older version is that, if you want to connect via
a cable for wired play, its connector port is the more ubiquitous USB-C instead of Micro USB. It also has a 3.5mm headphone jack for private listening, though
it can only be used if your controller is wired into your PC, not wirelessly.
</item 14>

<item 15>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The Steam Deck OLED now includes a Wi-Fi 6E radio (great if you have a modern router and connection to make use of it) and a dedicated Bluetooth module, which
allows for improved audio quality with wireless headphones, the option to wake the Steam Deck from a controller, and the capability to connect many Bluetooth
controllers for multiplayer. The haptics are noticeably improved, with a wider frequency range. And the touchscreen is markedly better — it’s responsive to the
point where I don’t feel the need to plug in a USB-C keyboard anytime I need to type a few words.

A review for spec specifics If you’re the sort of person who likes the nitty-gritty technical details of screens and batteries, we also recommend reading The
Verge’s review.

Valve also claims that the Steam Deck OLED is more repairable, which, mercifully, I didn’t have the need to test for myself. (Parts will once again be sold
through iFixit.)
</item 15>

<item 16>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Microsoft Activision: What does deal mean for gamers? Published 14 October

Image source, Getty Images

Microsoft has sealed its long-awaited deal for Activision Blizzard, and it's paid $69bn (£56bn) for the privilege.

That's a lot of money, but what does the deal actually mean for people the next time they pick up a video game?

Will Call of Duty still be on PlayStation?

This is the big question fans keep asking.

Call of Duty is one of the biggest-selling video game franchises of all time, ranking behind just Mario, Tetris and Pokemon.

The good news for Sony fans is it will be 2038 before it's even possible that the game could be an Xbox exclusive.

That's because Ubisoft has signed a deal giving it "cloud gaming" rights for every Activision Blizzard game, past and future, for 15 years.
</item 16>

<item 17>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
The original Steam Deck had a 7-inch 800p LCD running at 60Hz. The new model squeezes a 7.4-inch OLED screen into the same space, significantly shrinking the
bezels around the display. The new panel runs at the same resolution, but with a refresh rate of up to 90Hz. It’s also HDR, covering 110 percent of the P3 color
space with a peak brightness of 1,000 nits — the old model maxed out at around 400 nits. Like all OLED screens, it has pure blacks and near-instantaneous
response times. As before, anti-glare etched glass is available, but only on the premium model.

The Steam Deck OLED has a die-shrunk version of the same custom APU found in the original Steam Deck. The new APU is produced on a 6nm process, rather than the
older 7nm process.
</item 17>

<item 18>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
The performance is fast, the recharging is fast. It even looks fast. It has a bright, 120-Hz AMOLED screen, great speakers, and surprisingly good battery life
for all that. Our main gripe is the IP64 water- and dust-resistance rating, which is not nearly as good as other flagship phones.

Ugreen's charger is, as the name suggests, a 145-watt charger with a 25,000-mAh battery. It's surprisingly compact for the power it provides, although at 1.1
pounds, it's definitely not ultralight. There are two USB-C ports and one USB-A port. What sets the Ugreen apart is that you can actually draw 145 watts while
charging. That works out to one USB-C port at 100W and the other at 45W. Very few other batteries we've tested are capable of that feat.

Photograph: Anker

The Anker Nano is one of our favorite portable power banks, particularly for phones.
</item 18>

<item 19>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
Even still, Tencent is bigger than both Sony and Microsoft. Tencent is not a console manufacturer, so it isn’t a household name among most players, but it’s one
of the largest companies in the world, and it wields a ridiculous amount of financial power in video games. Tencent owns a portion of Bloober Team, Bohemia
Interactive, Don’t Nod, Epic, Paradox Interactive, PlatinumGames, Remedy Entertainment, Roblox and Ubisoft, among others. It has a majority stake in Supercell,
Grinding Gear Games, Klei Entertainment, Tequila Works, Techland, Yager Development and others. It fully owns Riot Games, Funcom, Sharkmob, Turtle Rock Studios,
and, of course, others. It also runs multiple internal development companies, including the Level Infinite and Tencent Games publishing labels.

Xinhua News Agency via Getty Images

Sure, Sony has a stake in Epic, but Tencent’s is bigger.
</item 19>

<item 20>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It has shockingly bright colors to go with its great contrast. Small bezels also aid in a super immersive picture, making this one of the best TVs for brighter
rooms.

Amazon's Fire TVs are a solid and affordable way to get a quality screen for very little money. This 65-inch model has Dolby Vision support for good colors, and
you can control it using your voice and Alexa.

Photograph: Hisense

The Hisense U8K is among the best-value TVs we've ever seen. It features a mini-LED display for ultra-bright colors and great contrast and is super easy to set
up and use thanks to the onboard Google interface. Learn more in our full review (8/10, WIRED Recommends).

Hisense is a purveyor of quality mid-tier TVs, and this U7 is no exception. If you're after a larger screen to enjoy sports, the 144-Hz native refresh rate
makes games (both real and virtual) look smooth as silk.
</item 20>

<item 21>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
Sony has been subtly expanding its roster — more subtly than Microsoft, at least — over the past three years, and it’s also made heavy investments in studios
like Epic Games and FromSoftware.

With this lineup, Sony is betting heavily on ongoing games, and it has 12 live-service titles in production right now, on top of Bungie’s Destiny franchise.
These include Haven’s Fairgame$ and a multiplayer Horizon title from Guerilla.

“By expanding to PC and mobile, and… also to live services, we have the opportunity to move from a situation of being present in a very narrow segment of the
overall gaming software market, to being present pretty much everywhere," Sony Interactive Entertainment president and CEO Jim Ryan said in 2022.

For the companies at the top, total domination is the goal.

Even still, Tencent is bigger than both Sony and Microsoft.
</item 21>

<item 22>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Smash Bros. Ultimate was released way back in 2018, so it's hard to call this an amazing deal, but the game remains one of the console's best and still
typically retails between $50 and $60 on its own. The Switch Online sub, meanwhile, goes for $8. If you're late to the Switch bandwagon, you could do much worse
for a free pack-in game — but keep in mind that Nintendo is expected to unveil its next console at some point in 2024.

Backbone One

Photo by Mat Smith / Engadget Backbone One $70 $100 Save $30 Both the USB-C and Lightning versions of this recommended mobile game controller are 30 percent off
for Black Friday. For the former, that's an all-time low. $70 at Amazon

The Backbone One mobile game controller is down to $70 at Amazon, Target, Backbone's online store and other retailers. That's a $30 discount.
</item 22>

<item 23>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The first thing to know about the Steam Deck OLED is that it’s not the Steam Deck 2. The Steam Deck OLED is a mid-cycle refresh from Valve, similar to the
Switch OLED upgrade, but there’s a lot more going on internally here. Its screen is better, its battery life is better, its thumbsticks are better, the haptics
are better, and its chip and thermals are better. One thing that hasn’t changed is its form factor — this is still one of the biggest babies on the handheld
block.

The new Steam Deck’s main upgrade is its OLED screen, which replaces the original LCD and, crucially, has native support for HDR and faster frame rates. The
OLED also has smaller bezels, making the display larger at 7.4 inches, compared with the original 7-inch screen.
</item 23>

<item 24>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Engadget

Even with improvements to the battery, thermals and weight distribution, the Steam Deck OLED is still more of a Wii U than a Vita. It’s a beast of a handheld,
and it makes the most sense as a portable console to use around the house, rather than a truly travel-ready device. The new model even comes with an extra-long,
2.5m charging cable, designed specifically with couch-based players in mind. I didn’t test out the docking station with the new Steam Deck, but Valve recently
released a SteamOS update that lets players take advantage of HDR and VRR on external displays, which only drives home the Wii U-ness of it all.

As far as software, you know the drill by now. Valve has rolled out labels for Steam games signifying how well they’ll work on the handheld, with four levels:
unknown, unsupported, playable and verified. Playable games generally come with a small caveat, like having to deploy the on-screen keyboard, while verified
games have been fully optimized for portable play.
</item 24>

<item 25>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Photograph: TCL

This is our favorite TV to recommend for most people. The mid-tier model (7/10, WIRED Recommends) comes equipped with quantum dot technology and support for
every high dynamic range (HDR) format for stunning colors. There's a game mode too, which uses software that can upscale 1080p to 120 frames per second. It's
worth noting that, unlike older models, this one comes with Google TV instead of Roku. This is also the lowest price we've tracked, so far.

WIRED reviewer Jaina Grey has spent a few years with this very large dual-subwoofer soundbar system from Japan. The two huge subwoofers deliver earth-shattering
bass, while the two side speakers and rear speakers provide more lifelike reproduction than soundbars that bounce sound off the walls for side and rear noises.
It also comes with support for all major object-based surround formats (like DTS:X and Dolby Atmos).
</item 25>

<item 26>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
And critically, Microsoft has a habit of making its big blockbuster games available to play on Game Pass, for a monthly fee, on the first day they release.

Image source, EPA-EFE Image caption, Bethesda, which is owned by Microsoft, launched its new game Starfield in 2023 - but only on Xbox and PC

It's up to gamers to decide for themselves whether it's a better deal to buy the game or pay to access it.

But it is worth noting this concerned the UK regulator so much it made sure Activision Blizzard games couldn't be streamed exclusively on Xbox for 15 years.

That might be because Microsoft has form here - when the hotly anticipated Starfield came out in September 2023 to critical acclaim, it was available
exclusively on PC and Xbox, and playable on Game Pass from day one.

If games are still on PlayStation, what's in it for Microsoft?

Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.
</item 26>

<item 27>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
The PDP Victrix BFG Wireless Controller for PlayStation 5, PS4, and PC in its Call of Duty: Modern Warfare II-branded black-and-gold design is on sale at Amazon
for $169.99 ($30 off). I know this controller looks very Extra (and it is), but it’s a very versatile DualSense alternative if you like FPS and fighting games.
It’s got multi-stage hair triggers, and its sticks and face buttons can be swapped out for an Xbox-style layout or as a six-button fightpad.

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

Wireless gaming headsets, Laptops, and PC accessories

Asus ROG Flow Z13 $ 893 $ 1300 31 % off $ 893 $ 893 $ 1300 31 % off The ROG Flow Z13 is a gaming tablet with a detachable keyboard, kickstand, and plenty of
chops for QHD gaming.
</item 27>

<item 28>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
When asked about the potential for future hardware — like a return of the Steam Machine or an updated Steam Controller — there were no firm updates, but there
does seem to be something happening. Griffais agreed that enabling the Steam Deck to work as a hybrid living room console was a "side goal" of the team, and
noted that everything Valve does to improve SteamOS will benefit other devices. Coomer added that Valve is still working internally on "a bunch of controllers
and prototypes." If SteamOS is being used on larger displays, the team would want to augment that experience with better input options. "We don't have any
announcements on that front, but it's why we're building prototypes and thinking about the future there," Coomer said.

The Steam Deck OLED will be available to order on November 16th at 1PM ET. Valve expects units to begin shipping as soon as orders start to roll in. The updated
pricing on the existing LCD models is already in effect.
</item 28>

<item 29>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 29>

<item 30>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$400 at Amazon (refurbished)

Jsaux Mod Case for Steam Deck $ 24 $ 30 20 % off $ 24 $ 24 $ 30 20 % off A protective modular case system for Valve’s Steam Deck. It consists of a base case
with grippy texture, a built-in kickstand, a removable lid, and a rear mounting system that can attach a power bank using an adjustable strap or Jsaux’s add-on
cooling fan. $24 at Amazon

Jsaux’s 45W USB-C charger with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a
Nintendo Switch or just about any USB-C phone or tablet. It’s just $15.19 ($3 off) right now at Amazon.

with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a Nintendo Switch or just about
any USB-C phone or tablet.
</item 30>

<item 31>
The best gifts to level up a home theater (Polygon, 2023-12-13T16:30:00+00:00)
If you buy something from a Polygon link, Vox Media may earn a commission. See our ethics statement .

The call of the couch gets stronger every year as new gadgets, movies, TV shows, and streaming services launch. As such, you may find yourself considering how
to curate a space to watch coveted new (and old) releases that doesn’t involve leaving the house, or paying for tickets and reserved seating. You’ll still have
to spend money on snacks, but not nearly as much.

A high-quality home cinema setup summons the most compelling parts of the silver screen into your own living room. Whatever it is you want to watch, upgrading
your home theater hardware and related accessories can enhance your viewing experience.

LG C3 OLED TV

A TV is the beating heart of the home theater experience, and the LG C3 is a compelling sell for cinephiles who want the best possible video quality.
</item 31>

<item 32>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
People have to take bigger bets to succeed, and it’s getting harder and harder. I wanted to get your take, as someone who I would argue has defined the iPad
kids generation, in what their relationship with games is going to be in the future as the model continues to change.

“We have nothing near a bull’s-eye on AAA gaming”

DB: Internally, we have nothing near a bull’s-eye on AAA gaming. Internally, there’s always a struggle to have all of our engineers working on midrange Android
phones as a primary, very difficult platform. So I think our focus is on performance, on midrange, low-end devices, rather than the high-end. Over time, you
could imagine even those low-end devices start to support more and more realism, and it becomes easier to deploy on the cloud, have an existing social network,
and those kinds of things. So there may be some natural evolution but definitely nothing deliberate on our part.

Jay Peters: Hi. Jay Peters with The Verge.
</item 32>

<item 33>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
It's our top pick in our best microSD card guide because it was the most consistent of the ones we tested, with some of the best overall speeds and all of the
important ratings that a good card should have: U3, V30 and A2. It'll be a great pick for your tablet, smartphone or Nintendo Switch, and it comes with a
full-sized adapter in case you need to use it with a camera or connect it to your computer.

Backbone One

The Backbone One is a well-built gamepad that snaps around the sides of your phone and works immediately with just about any game that supports controller
input. It’s also convenient for cloud streaming games from a console or PC. Right now both its USB-C and Lightning models are down to $70, which is $30 off.
That’s not an all-time low, but discounts on the device are relatively uncommon. We gave the One a positive review last year, and we currently highlight it in
our guide to the best handheld gaming systems.
</item 33>

<item 34>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It sports drift-free Hall effect sticks and is compatible with PC, Nintendo Switch, and Android.

8BitDo Ultimate Bluetooth Controller $ 56 $ 70 20 % off $ 56 $ 56 $ 70 20 % off The 8BitDo Ultimate Bluetooth Controller comes with its own charging dock,
features remappable controls, and is compatible with the Nintendo Switch, Steam Deck, and Windows PCs thanks to its Bluetooth and 2.4GHz connectivity. Unlike
the 2.4GHz-only version, it features drift-free Hall effect sticks. $56 at Amazon (black)

The RGB-ified PowerA Spectra Infinity Enhanced Wired Controller for Xbox and PC is on sale at Amazon for $29.99 ($15 off). In addition to its colorful lights,
it’s one of the cheapest controllers around to sport hair trigger lockouts.

for Xbox and PC is on sale at Amazon for $29.99 ($15 off). In addition to its colorful lights, it’s one of the cheapest controllers around to sport hair trigger
lockouts.
</item 34>

<item 35>
Teenage Engineering's K.O. II sampler proves the company can do cost-friendly cool (Engadget, 2023-12-19T15:00:38+00:00)
II. It’s still very portable, but feels a bit more “serious.” It’s also just very nice to look at, which is something Teenage Engineering is quite good at. The
model number, EP-133, indicates that we might see others in the line, so fingers crossed for giant calculator versions of other instruments, too.

In use

Fader fully checked and batteries in place, the K.O. II springs to life with a flourish of icons across its display. Those icons are actually fixed and not made
up of pixels. Teenage Engineering calls it a “Super segment hybrid display” which basically fuses the digital watch part with a bunch of colorful, cute custom
icons to let you know when certain modes or features are activated. It reminds me of the old Game & Watch handhelds where you can see where all the icons are
and they are simply switched on or off as needed.
</item 35>

<item 36>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
They're both rated for water and dust resistance and you can pair two for stereo sound.

Roku Streaming Stick 4K

Our favorite streaming stick, the Roku Streaming Stick 4K, has dropped to $38 for this sale. It packs a ton of features into an affordable package, including 4K
HDR streaming capabilities, Dolby Vision, AirPlay 2 and private listening when you have a pair of headphones. And since it's so small, it makes a great travel
entertainment device, too.

LG B2

The LG B2 OLED TV is down to $847 for a 55-inch model. That’s a new low and roughly $150 off its average street price in recent months. The B2 is the step-down
model from the C2 — which is also on sale at $1,097 for a 55-inch set — as it’s not as bright or color-rich with HDR content, it runs on a slower processor and
it has two fewer HDMI 2.1 ports.
</item 36>

<item 37>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The improved 90 Hz refresh rate falls short of the Asus ROG Ally’s 120 Hz, though it’s worth considering that the higher the frame rate, the faster the battery
drain — assuming you can even spot the difference between 90 Hz and 120 Hz.

You know what’s more interesting than a list of technical specs? Actually seeing the screen. It’s gorgeous. On Sunday morning, I picked at Sega’s Like a Dragon
Gaiden: The Man Who Erased His Name while watching football and Christmas movies with my family. The new Yakuza game looks fantastic on high settings at 60 fps,
its night sequences flaunting the OLED’s dark blacks and the abundance of neon signage showcasing the HDR.

I got so distracted pulverizing bad dudes that it took me some time to notice the Steam Deck OLED’s most welcome feat. When playing AAA games on the original
Steam Deck, I had always kept the handheld plugged into an outlet. But with the OLED model, a couple of hours had passed before I realized I’d forgotten to
connect the charger.
</item 37>

<item 38>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
However, its biggest benefit is its Gulikit Hall effect analog sticks, which are resistant to developing drift over time by design. By comparison, the
potentiometer-based sticks used in the Ultimate 2.4g (and all of the other controllers mentioned so far) bear no such guarantee. There’s a possibility you may
never experience the issue firsthand, but the anti-drifting sticks alone might be a reason for some to consider buying the Ultimate Bluetooth.

The Ultimate Bluetooth is similar in a lot of ways to Nintendo’s Switch Pro controller, with its motion control support, rechargeable battery, and
Nintendo-style face button layout. However, it doesn’t have all of the same features. For instance, it doesn’t support NFC, so you can’t tap an amiibo on it,
and its haptics aren’t up to par with Nintendo’s. However, it’s one of a few third-party Switch controllers that can wake your console from sleep. If it’s
paired, press the home button, then shake the controller to awaken the Switch.

Update (Nov.
</item 38>

<item 39>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 39>

<item 40>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 40>

<item 41>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
It is aiming to help any software play nice with ChatGPT and other LLM ecosystems.

What big eyes you have: Adobe continues to push for easier image editing, showing off its Project Stardust as a sneak preview of its next-gen AI photo editing
engine.

Holding back the tide: Creatives across industries are strategizing in a campaign that targets potential corporate abuse of AI technology. The conglomeration is
realistic about the ways that musicians and some other creatives could benefit on an individual level from automating parts of their work. The goal is that AI
tools “become ways for individual humans to make more money, work less, and compete with the corporations that exploit them.”

Tech you can touch

A while back I argued that Apple’s new AR headset is a game-changer for startups. It seems that’s likely the case at the high end. But more in the realm of
affordability, Meta Quest 3 takes a step closer to mainstream AR/VR, Brian reports.
</item 41>

<item 42>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Meanwhile Sophie, who was named Ubisoft's content creator of the year, told the BBC she "just wants the games to win".

"We want everyone to be able to play video games that they want to play, we want them to be accessible for everyone," she said.

"Obviously, we're going to have our opinions, but if the end result is good games, that's fine with us."

This Instagram post cannot be displayed in your browser. Please enable Javascript or try a different browser. View original content on Instagram The BBC is not
responsible for the content of external sites. Skip instagram post by cadaea Allow Instagram content? This article contains content provided by Instagram. We
ask for your permission before anything is loaded, as they may be using cookies and other technologies. You may want to read Meta’s Instagram cookie policy,
external and privacy policy, external before accepting. To view this content choose ‘accept and continue’. Accept and continue The BBC is not responsible for
the content of external sites.
</item 42>

<item 43>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Valve Valve Steam Deck OLED SCORE 89 Engadget 89 Critics - Not yet scored N/A Users - Not yet scored N/A Pros Improved battery life

Bright and smooth visuals

Better thermals

Feels less top-heavy

Long charging cable Cons Still ridiculously large

Seriously it’s so big

Valve Valve Steam Deck OLED This isn't the Steam Deck 2 some are waiting for, it's just a welcome improvement on an already good device. $549 at Steam

OLED screen

The HDR OLED display looks fantastic. It features a wider P3 color gamut, pure blacks and a peak brightness of 1,000 nits, compared with the original max of 400
nits. In action, this means the screen’s bezels meld with the black of any game, creating a more polished frame for retro aspect ratios and providing room for
higher-contrast colors. The screen on the new model doesn’t support variable refresh rates (VRR), but it now tops out at 90Hz, while the original could only hit
60Hz.
</item 43>

<item 44>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
I also like that it supports the latest high dynamic range codecs, so you'll get the brightest, most vibrant colors possible.

If you need a super large screen and you don't have a ton of cash lying around, this option from TCL is solid. It has support for the latest high dynamic range
codecs like Dolby Vision for great colors, and the built-in Fire TV interface features essentially any app you want. It's not the brightest or prettiest TV
ever, but it is big and has bold color.

Nanoleaf's 4D Kit (9/10, WIRED Recommends) can turn any movie or video game into a beautiful, immersive experience. The kit comes with both a trimmable light
strip that fits TVs as large as 65 inches, and Nanoleaf's 4D camera that captures the TV screen's colors and projects them onto the wall behind the TV. The
larger size is on sale, too, if your TV is between 65 and 85 inches.
</item 44>

<item 45>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This was a year of upheaval in video games. The industry has shapeshifted over the past 12 months, and it’s not all due to Microsoft’s lengthy acquisition of
Activision, Blizzard and King. While Xbox executives were defending the legality of a $69 billion deal that would create the third-largest video game studio in
the world, smaller companies were firing staff and shutting down entire teams, even amid fervent collective-bargaining efforts. It’s been a wild ride.

In 2023, the main factors molding the video game landscape were consolidation, layoffs and unionization, with each of these phenomena feeding into each other.
This past year, the video game industry shrank, even as it grew financially.

Consolidation

When Microsoft's purchase of Activision-Blizzard-King was finally approved on October 12, 2023 after nearly two years of regulatory hurdles, it became the
world’s third-largest video game studio by revenue.
</item 45>

<item 46>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
It’s just impossible to have that much content. So that content needs to come to the device in a very unique architecture where there’s very low latency,
there’s a lot of local 3D simulation, but at the same time, on the cloud, that content needs to load and connect very fast. And I think this architectural
inevitability of a 3D connection platform where we can go everywhere instantly is maybe what you’re thinking about or referring to. I would say, Apple, these
platforms, are very aware of this inevitable architecture for 3D and are actually very big supporters of it.

Andrew Melnizek: Hey. Andrew with The Verge. Last week, we saw some leaked internal emails from Microsoft’s Xbox CEO Phil Spencer, and he talked about the
future of AAA game publishing and development. It’s just really expensive. People have to take bigger bets to succeed, and it’s getting harder and harder.
</item 46>

<item 47>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—CA

Related Viewfinder is puzzle game heaven

24. Humanity

Developer: tha

Where to play: PlayStation 4, PlayStation 5, and Windows PC

Humanity looks like a modern art project, recalls memories of early PlayStation oddity, and comes (in part) from the team behind game of the future Rez
Infinite. But its most impressive feat is the way it gradually shifts genres, starting as a classic puzzle game, then taking on tower defense and shoot-’em-up
traits as it evolves into an all-out war. Think Braveheart, with a shiba inu general leading a troop of faceless, brainless low-polygon figures against a group
of angry, lightsaber-wielding, even lower-polygon foes. It’s the kind of design subtlety that stays in its lane yet builds on you, and before you realize it,
ends very differently than it began. Much like humanity itself? —ML

23.
</item 47>

<item 48>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game is a remarkably inviting take on a genre not exactly known for being accessible. But Hi-Fi Rush does away with hardcore precision in exchange for
gameplay that always subtly nudges you back toward keeping in time. Failing to attack on a drum stroke doesn’t mean failing a fight; you just don’t get a combo
multiplier. And the musical score never gets jarring as a punishment; punchy notes always play in time with the rhythm, even if you hit a button at the wrong
time. The result is a game that evokes the thrill of feeling like you’re acing it and getting into a flow, no matter your skill level. —N. Clark

29. Monster Hunter Now

Developer: Niantic

Where to play: Android and iOS

While Niantic’s post-Pokémon Go track record hasn’t been the most consistent, Monster Hunter Now shows the company at its best, with a refined combat system,
simple matchmaking, great monster variety, and extensive character upgrades.
</item 48>

<item 49>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
The focus of the M3 chips is enhanced graphical capabilities. Compared to the previous M1 chip, Apple asserts that the M3 renders at 2.5 times the speed and has
a CPU that is 30% faster. The event’s videos looked great (of course they did — they were produced by Apple), but one delightful quirk was that they were all
shot on iPhones, showing off that the phones are becoming more and more capable, even for professional work.

Magic Leap, an augmented reality hardware company, has replaced its CEO Peggy Johnson with Ross Rosenberg, marking the completion of its enterprise pivot.
Johnson joined Magic Leap in August 2020 and led the shift in business strategy. Her successor previously served as executive at Belden and First Solar, and
will now guide the company through its next period, as the company faces the daunting challenge of achieving profitability.

More from hardware land:

Is it a bird? Is it a plane?: Shield AI, a startup specializing in autonomous flying systems for the U.S.
</item 49>

<item 50>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
The range still tops out at $649, but you’re getting a lot more for your money: All of the hardware improvements, 1TB of storage instead of 512GB and an
improved carry case that can pop out into a slimmer shell that’s smaller and easier to fit in a bag. As mentioned, it also has the same anti-glare etched glass
as the outgoing 512GB LCD model.

Finally, there’s also a Limited Edition version of the 1TB model, with a translucent shell and a customized carry case, which will be sold at $679. We imagine
stocks will not last very long, as it looks pretty rad:

Valve

While there are no concrete updates on future hardware developments, Valve engineer Pierre-Loup Griffais noted that, so long as interest in handheld gaming
remains high, the company has "plans for successive generations of handhelds." For now, Griffais explained, it's important to Valve that developers don't need
to "split their attention" between different performance targets.
</item 50>

<item 51>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The HDR OLED model is what they would have released the first time around, if the technology had existed before 2022. The handheld market has evolved quickly —
in just over a year, the Steam Deck proved there’s widespread demand for handheld PCs, and its success helped drive chip makers and display manufacturers to
build hardware specifically for high-fidelity mobile play. This is great news for Valve and the Steam Deck, and also the other handhelds coming out of companies
like Ayaneo, ASUS, Ayn, Logitech, Retroid and Razer. Hell, maybe even Playdate will get an HDR OLED display one day. (Just kidding; Playdate is literally
perfect).

So, no, the HDR OLED refresh isn't the Steam Deck 2, but it is a welcome improvement on an already good device. The Steam Deck OLED is the facetuned,
photoshopped, spit-shined version of Valve’s handheld, and it features tangible, clever improvements.
</item 51>

<item 52>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
The immediate reality is a bit of a mess and a little complicated, but this, Valve says, will be the Steam Deck line-up moving forward:

256GB Steam Deck LCD ($399)

512GB Steam Deck OLED ($549)

1TB Steam Deck OLED ($649)

As a result of the changes, the 64GB LCD Steam Deck (previously sold at $399) will drop to $349, and the 512GB LCD (previously $649) will drop to $499. Once
Valve sells through its inventory of both, those lines will be discontinued. Valve says it will continue to support all LCD models with software updates.

So, the long-term lineup starts at the same $399 price, which gets you the old LCD Steam Deck, but with 256GB of storage instead of 64GB. The new step-up model
costs $20 more at $549, but comes with an OLED display and the improvements outlined above, plus double the storage.
</item 52>

<item 53>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Stunningly fast response times of 9.2 milliseconds and support for every current-generation console feature, by way of its four HDMI sockets, justified crowning
the C3 as the Best TV for Gamers.

We call this our best TV for gamers for a reason: It has a lightning-fast response time of 9.2 milliseconds, and it has four HDMI 2.1 ports to connect your PC,
Xbox, Playstation, and Switch. Outside of gaming, it works fantastically well as a TV, with perfect black levels, and a great center mount that helps you place
it on existing TV stands.

Extra large OLED TVs typically come with extra large price tags. This LG model is one of the rare deals that lets you have both top-tier image quality and a
massive display at a reasonable cost. Perfect black levels and gorgeous HDR make this one of the best TVs for larger rooms, especially if you like darker movies
and shows.

Photograph: Walmart

We've always liked Samsung's Frame models because they hide in plain sight.
</item 53>

<item 54>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 54>

<item 55>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
Manufacturers typically use die-shrinks to either improve performance or efficiency, and Valve has chosen the latter. The max frequency of both the GPU and CPU
are identical between the LCD and OLED models, so for developers tuning their games for Steam Decks, they only have a single performance target.

In concert with the more-efficient processor, there’s also a 25 percent larger battery with a 50Whr capacity, compared to the original’s 40Whr. According to
Valve, these changes combined result in a 30-50 percent increase in longevity between the two generations — the official battery life claim is "three to 12
hours." In our review, we measured a playtime increase of 62 percent when playing Hades on the OLED model versus our 18-month-old original. (Batteries degrade
over time, which explains why our gains were more pronounced.)

The new internals make the Steam Deck OLED marginally lighter, and also cooler to the touch when playing games, aided by a slightly larger fan.
</item 55>

<item 56>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Valve will be selling three models:

$649 - 1 TB OLED (up from 512 GB)

$529 - 512 GB OLED (up from 256 GB)

$399 - 256 GB non-OLED Steam Deck (up from 64 GB)

Plus, for a limited time, the company will offer a special edition 1 TB Steam Deck OLED made with a translucent shell for $679 — only in the U.S. and Canada.
Though let’s be real: This thing will sell like hotcakes and Valve will reconsider the definition of “limited supply.” Have I considered ordering one of these
limited editions? Yes. But I am also practicing restraint. Like, how many Steam Decks should one human have?

I suppose that’s the question, really. If you already have a Steam Deck, is the OLED model technically an incremental improvement? Yes. But you might find that
the screen and the battery justify the double dip.
</item 56>

<item 57>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
It’s less top-heavy, and it does technically weigh less. These small adjustments have made a noticeable difference during my playtime, and the device feels
slightly more manageable as a handheld — or maybe I’m just too distracted by all of its bright, pretty colors to care about the cramping in my palms.

The thumbsticks on the new handheld have an improved texture that shouldn’t turn gray after a few months’ use, and they feel perfectly serviceable. In my
hands-on time so far, I've found that the OLED touchscreen responds immediately to input, and the haptic feedback on the built-in trackpads feels even more
precise, populating in reactive pin-pricks under the textured plastic.

I spent a few cozy nights on my couch swapping between the LCD and OLED Steam Decks, and honestly, after I’m done with this review, I’ll probably retire my
original model. The Steam Deck OLED is sharper and more responsive; indie games, AAA games and plain old Steam menus look so much better on the new hardware.
</item 57>

<item 58>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
Surprise! Valve has announced a new Steam Deck and — double surprise — we’ve already reviewed it. It might not look like a big change from the outside, but the
Steam Deck OLED is a thorough mid-cycle refresh of a machine that’s not even two years old. At the same time, Valve is also adjusting the configuration of its
entry-level model, making it a far more compelling option. Apologies to anyone who literally bought a Steam Deck yesterday.

At an event held for press prior to the device's launch, Greg Coomer, a product designer at Valve, called the new model "the definitive version of the Steam
Deck." He explained that the device contains many things the company wanted to include at the LCD model's launch but wasn't able to, along with some additions
based on community feedback.

As its name suggests, the most noticeable upgrade to the Steam Deck OLED is the display. The original Steam Deck had a 7-inch 800p LCD running at 60Hz.
</item 58>

<item 59>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
Epic Games will specifically reference one agreement it had made with the OEM OnePlus, to make Epic games available on its devices through the Epic Games app.
But OnePlus had to cancel the deal over concerns that the arrangement would have it bypassing the Google Play Store. The case will also examine a deal between
Google and Samsung that Epic says was designed to prevent the Galaxy Store from being a competitive threat and require Google Play Billing on apps distributed
by Samsung.

Epic will argue Google’s developer agreements are anti-competitive

A second set of agreements Epic will highlight are those between Google and Android app developers themselves. One such program, the “Project Hug” initiative, a
part of the Google Games Velocity Program, will be cited as an example of where Google paid competitors not to distribute their apps on Android outside of the
Play Store by targeting those that were most at risk of attrition from Play, then approaching them with a monetary offer.
</item 59>

<item 60>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Image source, Getty Images Image caption, Ubisoft is perhaps best known as the developer and publisher of stealthy action-adventure franchise Assassin's Creed

Microsoft had to agree to this to get the deal past UK regulators, who were worried about the company dominating the cloud industry.

If you don't know - cloud gaming is when people stream games over the internet - the much-touted "Netflix for games".

The big subscription services in gaming right now include Ubisoft+, as well as Sony's PlayStation Plus and Xbox Game Pass.

So, will Call of Duty be on Game Pass?

In a post on X on Monday, Activision Blizzard said it expects to start adding its titles to Game Pass starting next year - meaning it's quite possible the new
Call of Duty, amongst other games, will be playable on Xbox from day one.

Prior to this deal, Sony was usually the company benefiting from exclusives with Call of Duty - often meaning early access to the game, testing, and bonus
features - but now that may well be a thing of the past.
</item 60>

<item 61>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$59 at Amazon

Storage for consoles and PCs

A massive 1TB SanDisk Extreme microSD card is now $89.99 $79.99 ($13 off) at Amazon. That can store a whole lot of games on a Steam Deck or Nintendo Switch.

Samsung Evo Select microSD card (512GB) $ 30 $ 40 25 % off $ 30 $ 30 $ 40 25 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $30 at Amazon

Western Digital WD_Black SN850X SSD $ 70 $ 180 61 % off $ 70 $ 70 $ 180 61 % off The WD_Black SN850X is one of the fastest M.2 drives around, with a sequential
read speed of up to 7,300 MB/s and a write speed of up to 6,600 MB/s.
</item 61>

<item 62>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$50 at Best Buy

Google Nest Hub (second-gen) $ 60 $ 100 40 % off $ 60 $ 60 $ 100 40 % off The second-gen Nest Hub is Google’s smallest smart display, with a seven-inch
touchscreen that can automatically adjust itself to the lighting in your room. What’s new in the latest version is its ability to automatically track your sleep
patterns with its Soli radar chip. Read our review. $60 at Walmart

The best gaming deals

Sony InZone H9 $ 245 $ 300 18 % off $ 245 $ 245 $ 300 18 % off The H9 is at the top end of Sony’s InZone gaming headsets. It features active noise cancellation,
compatibility with both PCs and the PlayStation 5, and can simultaneously connect to two devices (one over 2.4GHz wireless and one over Bluetooth).
</item 62>

<item 63>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
This investment alone means any time you buy a game built on Epic’s Unreal Engine, Tencent (and Sony) is getting a cut. Tencent is the biggest investor in
games, with thousands of tendrils across the industry — if you played something this year, Tencent was probably involved.

On a smaller scale, companies like Netflix and Devolver Digital have also dabbled in acquisitions recently. Devolver started buying studios in 2020, and it now
owns Croteam, Dodge Roll, Doinksoft, Firefly Studios, Nerial and System Era Softworks. Annapurna Interactive bought South African studio 24 Bit Games in
November. Netflix launched its Games division in 2021, and it’s already purchased four studios, including Oxenfree developer Night School and Alphabear company
Spry Fox.

Night School co-founder Sean Krankel told Engadget in June that the move to Netflix was a boon for the studio, providing financial security, a dedicated working
space and plenty of marketing support for its projects.
</item 63>

<item 64>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The updated display is the highlight of the device, while things like faster charging, improved antennas and smoother haptics are welcome bonuses. More
importantly, this is Valve renewing its commitment to portable PC gaming, and that’s a relief to see. The Steam Deck is the granddaddy of handheld PCs and Valve
has the resources to continue innovating in this space. For now, the OLED model is a half-step toward the Steam Deck 2, which may be the final version of the
device — unless Valve finally learns how to count to three.
</item 64>

<item 65>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
To survive after the Wii U, Nintendo had to bring together its console and handheld designers and create something unlike anything on the market, without
sacrificing what had gotten the company to that point. As the sun sets on the Switch, after an unprecedented run of success, along with arguably the best
entries in many of the company’s biggest franchises, we get Super Mario Bros. Wonder.

Like the Switch itself, Wonder is a collision between the traditional and the new. A game that’s the same as it ever was and nothing like Mario has ever been.

Super Mario Bros. Wonder will be released Oct. 20 on Nintendo Switch. The game was reviewed on Nintendo Switch using a pre-release download code provided by
Nintendo. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 65>

<item 66>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Playing the Steam Decks back-to-back highlighted another significant quality-of-life improvement: heat management. My palms have gotten toasty playing the OLED
model, but they haven’t broken a sweat like they often do with the original. The new fan may be larger, but it’s not any louder, and it clearly works a treat.

The Steam Deck OLED has a new Wi-Fi 6E module and improved antennas that should enable faster downloads for anyone with a compatible router. I don’t have a 6E
router or multi-gigabit Wi-Fi, but with a regular Wi-Fi 6 router, the top download speed I saw on the new Steam Deck was 562mbps, which was about 10 percent
faster than the old Steam Deck, and 10 percent slower than the speeds I get on my MacBook Pro. The device uses Bluetooth 5.3 and adds a dedicated antenna, which
should improve functionality when using Wi-Fi and Bluetooth at the same time.
</item 66>

<item 67>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
The battery also lasts more than a day.

Google Pixel 7A Photograph: Google

This is our favorite smartphone for most people (8/10, WIRED Recommends), and this is an incredible price (and the lowest we have tracked). It has smooth
performance, a nice bright screen, excellent cameras, and even features like wireless charging. The battery life is just OK.

We have a lot of other good cheap phone recommendations here, but this Motorola is fine and performs well for the money. It will only get one OS update (to
Android 14), but it will get three years of security updates. It comes with an NFC sensor so you can make contactless payments, a headphone jack, and a microSD
card slot. Read our Best Motorola Phones guide for more.

OnePlus 11 Photograph: OnePlus

The OnePlus 11 (7/10, WIRED Recommends) is fast. The performance is fast, the recharging is fast. It even looks fast.
</item 67>

<item 68>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
The updated display is smooth, crisp and bright, like a perfect lemon tart. (Even then, I do not recommend licking the screen.)

Battery life

One of the downsides of the first Steam Deck was its short battery life, which maxed out at eight hours, and that was only under ideal conditions. Valve says
the new Steam Deck battery will last 30 to 50 percent longer, depending on how you’re playing, and it charges faster — the company claims it will go from 20
percent to 80 percent in 45 minutes.

Custom AMD APU

The Steam Deck OLED has a die-shrunk version of the custom AMD APU found in the original Steam Deck — same CPU and GPU, just more efficient. This is the process
Sony takes advantage of to build the PS4 Slim and PS5 Slim, but instead of collapsing the Steam Deck around smaller hardware, Valve chose to add a bigger
battery and larger fan to its existing chassis.
</item 68>

<item 69>
The Steam Deck OLED arrives November 16 with an improved screen and longer battery life (Engadget, 2023-11-09T18:00:32+00:00)
Other improvements include support for both Wi-Fi 6E and Bluetooth 5.3, together with a new antenna array that will give a better experience when using both at
the same time. There’s also a reworked power supply (it has a logo now!) with a longer 2.5m cable that will charge the OLED model from 20 to 80 percent in “as
little as 45 minutes.” The thumbsticks have also been made 1mm taller, and the touch pads' haptics are slightly sharper.

Valve

The Steam Deck OLED starts at $549, and will replace all but the entry-level model in the range.
</item 69>

<item 70>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 70>

<item 71>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The Evo Select is our "best value" pick: It's slower than the other two, but it's cheaper, and its losses won't be hugely noticeable in devices that can't take
advantage of the extra performance such as the Switch. Each card comes with a 10-year warranty.

PlayStation DualSense Wireless Controller

Amazon, Walmart, PlayStation Direct and several other retailers have discounted a bunch of PlayStation DualSense controllers ahead of Black Friday, including
many of the colorways that typically go for $75. You can pick up Cosmic Red, Starlight Blue, Nova Pink and other models for $50 each, which is just about a
record-low price. These controllers work with the PS5 as well as PC, and they sport adaptive L2 and R2 triggers, haptic feedback and a built-in mic array.

Xbox Wireless Controller

If you need a spare gamepad for your Xbox, meanwhile, official Xbox Series X/S Wireless Controllers are as low as $40 at Microsoft and Best Buy.
</item 71>

<item 72>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
This is the newer, faster version of one of our top picks in our Best Cheap Laptops guide. You're getting a newer Intel chip (13th gen i5), more RAM (16
gigabytes, a must-have with Windows 11), and a nicer IPS display all for the same price as the pick in our guide. Again, it's not a gaming rig, but it's fast
enough for everyday tasks like browsing the web and editing documents.

Photograph: Amazon

This is a good deal on an excellent controller, and the price extends to several different color options. Our favorite part about the DualSense controller is
the way the haptic feedback works. Rather than random rumbles, you'll feel directional and immersive feedback—almost like surround sound, but in a controller.

Nearly any monitor can be rotated to be a vertical monitor, and we love them for a work-from-home setup. However, the LG DualUp is made to be vertical and comes
with a wider aspect ratio (16:18) to accommodate its upright lifestyle.
</item 72>

<item 73>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

It appears, at first glance, that Valve cribbed from Nintendo’s playbook with the Switch OLED, for which Nintendo upgraded the device’s screen but not its guts.
In terms of raw power, the Steam Deck OLED is identical to the original Steam Deck. Valve says this synchronicity is meant in part to continue to provide
developers with a single goal when optimizing their games — though it promises that the Steam Deck 2 (which the company hopes to release in two to three years)
will have a generational power leap.

For those who haven’t tried a Steam Deck, though, I wouldn’t wait for its sequel. Because while Valve hasn’t upped the horsepower, it has improved practically
everything else.
</item 73>

<item 74>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
For developers, this means the device has the same performance targets as the original and there’s no need to create games specifically for the new hardware. In
the end, the device weighs about 30 grams less than the original model, or the equivalent of five quarters.

Engadget

In use

Which leads us to the bad news for my tiny hand gang. The Steam Deck OLED is the same monstrous size as the original: 11.7 inches long, 4.5 inches tall and
nearly 2 inches thick. The thumbsticks on the new model are actually 1mm taller than the first version. This was one of my main complaints about the Steam Deck
when I first reviewed it: I have smaller-than-average hands, and the Steam Deck looks and feels absolutely ridiculous when I’m holding it. It’s just massive, no
matter how long my manicure gets. However, the OLED model feels more balanced than the original. It’s less top-heavy, and it does technically weigh less.
</item 74>

<item 75>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$893 at Amazon

Sony InZone H3 $ 58 $ 100 42 % off $ 58 $ 58 $ 100 42 % off The InZone H3 is the wired (3.5mm / USB-A) model in Sony’s latest lineup of gaming headsets, which
are compatible with both PlayStation and PC. You can customize the audio profile of InZone headsets with the InZone companion app and Sony’s Spatial Sound
Personalizer. $58 at Amazon$60 at Best Buy

Elgato Stream Deck Mini $ 59 $ 80 26 % off $ 59 $ 59 $ 80 26 % off Elgato’s Stream Deck Mini is a smaller, six-key version of its popular macro pads. Its LCD
keys can be customized to offer quick one-button macros during a livestream, or it can simply control shortcuts on your computer and connect to your smart home.
</item 75>

<item 76>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Google Pixel Tablet

Photo by Cherlynn Low / Engadget Google Pixel Tablet $409 $499 Save $90 The 11-inch Pixel Tablet comes with a charging speaker dock that allows it to double as
a smart home hub. This deal marks a new all-time low. $409 at Amazon

The 128GB Google Pixel Tablet is down to $409, which is $90 off and a new low. The 256GB model is also on sale for $509. While we think Samsung’s Galaxy Tab S9
works better purely as a tablet, Google’s 11-inch slate still gets you a sharp LCD display, a speedy Tensor G2 chip and an easy-to-hold design that weighs just
over a pound. Its big hook, however, is that it can attach to an included charging speaker dock and double as a Nest Hub Max-style smart display. Android still
isn’t as optimized for large screens as iPadOS, but if that extra functionality sounds useful to you, the Pixel Tablet is worth a look.
</item 76>

<item 77>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
If you want to jump in head-first with Proton services, the company has discounted Proton Unlimited, which includes access to VPN, Mail, Calendar, Drive and
Pass, to just under $9 per month for the first year.

LG A2 OLED TV

We expect to see many more TV deals as we get closer to Black Friday, but for now one standout is LG's 48-inch A2 OLED TV on sale for a new low of $550 at Best
Buy. This is an entry-level model from 2022, so it's limited to a 60Hz refresh rate, lacks HDMI 2.1 ports and doesn't support other gaming-friendly features
like VRR. That said, it's still an OLED TV, so it delivers deep contrast, bold colors, wide viewing angles and low input lag. At this price, it should be a nice
step-up option for smaller or secondary rooms. Just note that it can't get as bright as higher-end OLED sets, so it's best situated away from direct sunlight.
</item 77>

<item 78>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
As the owner of the Xbox ecosystem, Microsoft was already a massive player in video games, but purchasing a tentpole AAA studio solidified its position in the
top three. Activision and Blizzard are the owners of Call of Duty, Diablo, Overwatch, World of Warcraft and Starcraft, but the real meat of this deal comes from
King, the mobile division. King operates Candy Crush Saga, a game with 238 million monthly active users, which is more than twice as many as Activision
Blizzard’s combined player bases. Candy Crush Saga has generated more than $20 billion in lifetime revenue, and King routinely outperforms Activision and
Blizzard in terms of quarterly returns. Mobile gaming remains a huge business, especially in the Chinese market, which represents the largest and most lucrative
audience in video games.

Though the $69 billion Activision deal was the biggest in Microsoft’s history — that would be its $26 purchase of LinkedIn in 2016 — it wasn’t the company’s
first video game acquisition.
</item 78>

<item 79>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Accept and continue The BBC is not responsible for the content of external sites. End of instagram post by cadaea

But not everyone is positive.

Once upon a time, Activision games Crash Bandicoot and Spyro the Dragon were PlayStation exclusives, and some fans don't want to see a permanent switch to
Microsoft somewhere down the line.

It's even led some fans to make petitions calling for Microsoft to keep the games playable on all consoles in perpetuity.

What does it mean for the UK?

Activision Blizzard alone has studios in London, Guildford and Warrington. The business also owns King, the Stockholm and London-based makers of Candy Crush
Saga.

Image source, Getty Images Image caption, Activision Blizzard itself owns many developers, including the maker of Candy Crush Saga

Altogether this deal means more UK studios coming under the control of Microsoft.

Ukie, the body that represents games companies, told the BBC that this kind of international investment was "a crucial part" of the UK industry.
</item 79>

<item 80>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
The panel has a wider color gamut (110% DCI-P3, for the visual obsessives) and the beautiful, inky blacks that OLED dorks like myself adore.

Steam Deck OLED’s bigger, better battery Valve’s promise of 30-50% more battery raised one obvious question: Is that comparing the OLED model with a Steam Deck
running its original firmware (which had poor battery life), or a Steam Deck using the latest firmware? Valve’s answer: the latter! So if you’re a Steam Deck
owner, expect those big battery improvements over your current Steam Deck experience.

The OLED panel also has a 90 Hz refresh rate — perfect for frame doubling from 45 frames per second. In case that jargon means nothing to you, suffice it to say
that gameplay on the Steam Deck OLED looks smoother.
</item 80>

<item 81>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
PS5 Slim + Call of Duty: Modern Warfare III bundle

You can get Call of Duty: Modern Warfare III for free with this $499 PS5 Slim bundle that’s roughly $60 off the price of buying each separately and available at
multiple retailers. Sony announced this new svelte version of its console last month and it’s been popping up sporadically across the internet since then.
Depending on the model you choose, it’ll be up to 24 percent lighter than the standard PS5 and it will take up about 30 percent less space overall.

Nintendo Switch OLED + Super Smash Bros. Ultimate bundle

The main Nintendo Switch deal for Black Friday bundles the $350 Nintendo Switch OLED with a digital copy of Super Smash Bros. Ultimate and a three-month
individual subscription to Nintendo Switch Online for no extra cost. This offer is available at Walmart, Target, GameStop, Best Buy and Nintendo's own online
store. Smash Bros.
</item 81>

<item 82>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
That said, its contrast, colors and motion performance will still be a significant upgrade if you’re upgrading from a more basic LED TV. LG’s new B3 TV promises
a cleaner webOS interface, but it’s priced a good way higher as of this writing. If you want an OLED TV for less than $1,000, the B2 should be a better value.

Hisense U6K

If you want a more affordable TV, the Hisense U6K is also on sale, with the 55- and 65-inch models down to $400 and $548, respectively. We’ve seen these deals
before, but each matches an all-time low. The U6K is has received generally positive reviews around the web, as it's one of the few budget-level sets with
quantum dots, full-array local dimming and a mini-LED backlight. All of that should help it deliver better contrast and color volume than most TVs in its price
range.
</item 82>

<item 83>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Google learned from its previous generations of earbuds and made the best model yet with the Pros; they have improved sound quality, a comfortable design with
reliable touch controls and good noise cancellation and battery life.

Google Pixel Tablet

The Google Pixel Tablet is on sale for an all-time low of $399 at several retailers, including Amazon, Target, Best Buy and Google's own online store. That's
$100 off the 11-inch slate's list price and $10 less than the deal we saw during Amazon's Prime Big Deal Days sale last month. We gave the Pixel Tablet a review
score of 85 earlier this year: Its crisp LCD display, clean software and solid Tensor G2 chip make it a solid Android tablet in its own right, but its biggest
selling point is the charging speaker dock that comes with it. Plop the Pixel Tablet onto that and it becomes a Nest Hub Max-style smart display and smart home
hub.
</item 83>

<item 84>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We strongly recommend OnePlus’ magnetic keyboard, which is also on sale for $100 ($50 off), however, if you purchase directly from the company's website, you
can get the keyboard bundled for free.

The 9th-gen iPad (8/10, WIRED Recommends) is our favorite iPad for most people, even though it's one generation behind. Aside from costing less than the current
10th-gen model, it is still compatible with the same accessories as the first-gen Apple Pencil. It retains the physical Home button with Touch ID at the bottom
of the screen.

Pixel Tablet Photograph: Google

Google's Pixel Tablet (7/10, WIRED Recommends) is part tablet, part smart display. It comes with a charging dock that doubles as a speaker, so you can pump out
the tunes and get answers from Google Assistant at a moment's notice. Take it off the charger and you get a full Android tablet experience.
</item 84>

<item 85>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It streams in 4K, supports HDR color, and is compatible with Alexa.

Games and gaming accessories

Mass Effect Legendary Edition $ 12 $ 60 80 % off $ 12 $ 12 $ 60 80 % off A compilation of the first three Mass Effect games repackaged and optimized for 4K with
reduced load times, improved performance, and various gameplay tweaks. $12 at Amazon (Steam code)

Samsung Evo Select microSD card (512GB) $ 25 $ 35 29 % off $ 25 $ 25 $ 35 29 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $25 at Amazon

Staff favorites and miscellaneous tech

ChomChom pet hair remover $ 20 $ 32 38 % off $ 20 $ 20 $ 32 38 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 85>

<item 86>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
We test dozens throughout the year. Check out our Best Laptops, Best Cheap Laptops, Best Linux Laptops, and Best Gaming Laptops guides for more options.

Nintendo Switch OLED Photograph: Nintendo

The Nintendo Switch OLED (8/10, WIRED Recommends) typically sells for $349, but this bundle includes a digital download of Super Smash Bros. Ultimate as well as
a three-month Nintendo Switch Online membership. Those extras usually cost $60 and $10, respectively, so it's like you're getting $70 worth of bonuses for free.

We like the 14-inch version of this laptop, which features most of the same components. You get an AMD Ryzen 7 (7730U) processor, 16 gigabytes of RAM, and 512
gigabytes of storage with a 16-inch touchscreen. That's plenty of power for just about everything, and the large screen is nice for editing photos and browsing
the web. It's not a good choice if you're a video editor or gamer, but it'll do for the rest of us.
</item 86>

<item 87>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This deal applies to the 51-mm size, but the 42-mm and 47-mm sizes are also on sale.

We liked (but didn't love) the Withings Move smartwatch when we tried it. One of our chief complaints was its lack of heart rate monitoring, but that's an issue
the Withings Steel HR has resolved, adding this crucial feature to what was already an elegant, subtle smartwatch. It has typical analog watch hands, with a
smaller monochrome display for basic data, and it won't buzz your wrist all day with every single notification.

Got an Android phone? We really liked using the TicWatch Pro 5, mostly because its battery stands out among competitors like Google, Samsung, and Apple. We
easily get three days of average use, and Mobvoi’s unique dual-display technology lets you stretch the battery life even further. It’s powered by Qualcomm’s
Snapdragon W5+ Gen 1 chipset, which is a newer and more efficient processor.
</item 87>

<item 88>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Because while Valve hasn’t upped the horsepower, it has improved practically everything else. The Steam Deck OLED has longer battery life, faster Wi-Fi, and a
stand-alone Bluetooth module. And the screen isn’t just OLED; it’s HDR OLED — the first HDR OLED screen on any gaming portable, with a peak brightness of 1,000
nits for HDR content and 600 nits for SDR (for comparison, the original screen’s peak brightness was 400 nits). And somehow, with all of these additions, the
Steam Deck OLED is lighter.

So, goodbye, old Steam Deck; hello, new Steam Deck.

The Steam Deck OLED delivers on Valve’s original promise

OLED is in the name for a reason.

The OLED panel in the new Steam Deck is lighter, thinner, and more power efficient than its LCD predecessor. It’s also bigger and faster. Though the device has
the same shape as the original Steam Deck, smaller screen bezels allow for a display that’s slightly larger, at 7.4 inches compared to 7 inches.
</item 88>

<item 89>
Steam Deck OLED review: It's just better (Engadget, 2023-11-09T18:00:38+00:00)
Currently, more than 10,000 titles on Steam fall under the playable or verified labels, with more added every day.

When will the Steam Deck OLED be available?

The Steam Deck OLED will go on sale on November 16th at 1pm ET, and Valve has units ready to ship that same day. The company has lowered the price of its LCD
lineup and will sell through its backstock of 64GB and 512GB models until they’re all gone. It’ll continue selling the 256GB LCD model at a reduced price of
$400, while the 512GB OLED model will cost $550 and the 1TB OLED model will cost $650. There’s also a limited edition 1TB OLED version priced at $680 that comes
with a special carrying case, a translucent gray body and orange accents.

Valve

Wrap-up

According to the developers I spoke with at Valve, this is the definitive version of the Steam Deck.
</item 89>

<item 90>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.

Ubisoft may have the streaming rights to Activision Blizzard games for 15 years, but increasingly nowadays game companies make much more money from in-game
purchases, also known as microtransactions.

According to Statista, the firm raked in $5.89bn in 2022 from microtransactions, downloadable content and royalties - more than three times the $1.6bn it made
from selling the games themselves.

Sony gets around a 30% cut of purchases made in-game, though the exact figures will change between games. Either way - it means an in-game purchase in Call of
Duty on PlayStation will now be directly funding a rival.

What do fans think?

BBC Newsbeat spoke to fans at gaming convention EGX this week to get their take on the deal, with Oliver, 16, saying he thought it might be good news for Call
of Duty.

"It will just expand the market for gaming, because it's a company with more money to fund the games," he said.
</item 90>

<item 91>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As we donned Samus’ suit and explored strange planets, aggressive alien lifeforms could now get right in our faces, forcing us to dodge, strafe, and roll (in
morph ball form, naturally) using all three dimensions. No longer would we sit back and watch as Samus dipped her toe into a pool of lava; in first-person, as
molten fire spread over our visor, we’d really feel the pressure to find that Varia Suit upgrade. And perhaps most importantly, from behind Samus’ visor, we
gained the ability to scan our enemies and environment, collecting and translating logs from the long-dead Chozo aliens who once inhabited these now-hostile
places.

The world of Prime is harsh and unrelenting. (Save points will, at times, be quite far from one another.) But it’s worth buckling down and pushing through the
pain points to discover this world’s secrets. —M. Myers

18.
</item 91>

<item 92>
The Steam Deck OLED improves much more than its screen (Polygon, 2023-11-09T18:00:00+00:00)
Yes. But you might find that the screen and the battery justify the double dip. For someone like me, who puts hundreds of hours into the Steam Deck each year,
the upgrade is inescapable.

And if you don’t have a Steam Deck? How many times can I say it: This is my favorite console ever. And it just got better.

The Steam Deck OLED will be available Nov. 16 to purchase through the Steam storefront. The hardware was reviewed with a unit provided by Valve. Vox Media has
affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via affiliate links. You can find
additional information about Polygon’s ethics policy here .
</item 92>

<item 93>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
It now owns more than 20 different gaming studios altogether.

We've mentioned several big games already, but there's even more which are about to fall under Microsoft's umbrella.

It's a long list, but some of the big names include:

Tony Hawk's Pro Skater

World of Warcraft

Diablo

Overwatch

Candy Crush Saga
</item 93>

<item 94>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
In the past decade, Embracer grew its portfolio to cover more than 100 game studios, including Volition (Saints Row), Coffee Stain (Goat Simulator), Free
Radical Design (TimeSplitters) and Zen Studios (Pinball FX). The holding company also secured the rights to The Lord of the Rings in 2022, promising to turn it
into “one of the biggest gaming franchises in the world.”

Volition

In June 2023, Embracer announced a six-year, $2 billion funding deal had fallen through, and it was going to restructure — meaning, layoffs and studio closures.
Since this announcement, Embracer has shut down Volition, Free Radical Design and Campfire Cabal, it divested Goose Byte and it’s fired developers at Saber
Interactive. More than 900 people lost their jobs during these moves. Meanwhile, Embracer’s share price rose by 11 points in November.

This wasn’t the only layoff round of the year.
</item 94>

<item 95>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
The GameSir G7 wired controller for Xbox and PC is on sale for $35.99 ($9 off) at Amazon. It’s a straightforward third-party gamepad, though it also has two
programmable rear buttons, clicky face buttons, and a paintable front shell that is attached with magnets.

for Xbox and PC is on sale for $35.99 ($9 off) at Amazon. It’s a straightforward third-party gamepad, though it also has two programmable rear buttons, clicky
face buttons, and a paintable front shell that is attached with magnets. Another nifty GameSir controller on offer is the T4 Kaleid, which is on sale for $33.59
($8 off). This is the first time the transparent wired controller with RGB lighting has gone on sale. It sports drift-free Hall effect sticks and is compatible
with PC, Nintendo Switch, and Android.
</item 95>

<item 96>
Video games in 2023: Acquisitions, layoffs, unions (Engadget, 2023-12-19T14:30:37+00:00)
Microsoft owns nearly 40 developers and it bought a chunk of those in the past five years. The Xbox umbrella covers 343 industries, Arkane Studios, Bethesda,
Compulsion Games, Double Fine Productions, id Software, Infinity Ward, Mojang Studios, Ninja Theory, Playground Games, Tango Gameworks and Turn 10, among dozens
more.

Charley Gallay via Getty Images

With these studios at its back, Microsoft is leaning hard into cloud gaming while attempting to build a device-agnostic ecosystem powered by the Xbox brand.
These moves are designed to unlock the mobile market even more, putting Xbox games on all devices, everywhere, all the time.

Still, Sony is bigger than Microsoft by revenue. Though Microsoft is often the face of the game-studio acquisition spree, Sony is the owner of 21 development
teams, including Bungie, Guerrilla Games, Haven Studios, Housemarque, Insomniac Games, Media Molecule, Naughty Dog and Sucker Punch Productions.
</item 96>

<item 97>
14 Best Deals: TVs, Keyboards, Mice, Chargers, and Earbuds (Wired, 2023-10-19T15:56:15+00:00)
It even comes with an excellent centered pedestal mount that makes it easy to place in your living room.

For gamers, the LG C3 is our top TV pick. Beyond the usual benefits of LG's OLED panels, like perfect black levels, it has features that are appealing for
gaming, including a 120-Hz refresh rate for super smooth gameplay and 9.2 millisecond response time to reduce any input lag during fast-paced games.

One of the best upgrades you can make to your TV is adding a soundbar to replace the mediocre speakers built into the TV itself. This soundbar from Polk is one
of our favorites. It comes with a subwoofer that boosts all those deep, booming notes Christopher Nolan likes so much, and it has several audio presets that can
tune the sound based on what type of media you're watching.
</item 97>

<item 98>
Apple 16-inch M3 Max MacBook Pro review: A desktop among laptops (TechCrunch, 2023-11-06T14:00:15+00:00)
GPU updates were the centerpiece of the news for several reasons. One is a feature the company calls Dynamic Caching. Apple writes,

With Dynamic Caching, only the exact amount of memory needed is used for each task. This is an industry first, transparent to developers, and the cornerstone of
the new GPU architecture. It dramatically increases the average utilization of the GPU, which significantly increases performance for the most demanding pro
apps and games.

More simply put, the idea is allocating just the right amount of local memory to a given task. It’s something Apple has been working on for a while. The other
two additions should be more familiar for anyone who’s spent time behind a game controller. The first is ray tracing, a feature designed to bring added realism
to the gaming experience, though more accurate depictions of lighting and reflections.

That feature is now hardware-accelerated, along with mesh shading. The triangle computer shader makes processing complex geometrical images more efficient.
</item 98>

<item 99>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
As with the DualSense deal above, this discount applies to various colors. Typically, we see the gamepad retail between $50 and $60 depending on the colorway.
The Series X/S controller doesn't have the DualSense's advanced haptics and requires AA batteries for power by default — we recommend grabbing a rechargeable
set — but some will always find its shape and asymmetrical joysticks more comfortable. It's also simpler to set up and use on PC.

PS5 + Marvel’s Spider-Man 2 bundle

If you or someone you love hasn’t gotten their hands on a PS5 yet, a new Black Friday bundle pairs the $500 console with the new (and critically acclaimed)
Spider-Man 2 game for no extra cost. The PS5 remains one of the best gaming consoles you can get right now, and we found the open-world game to be even better
than its predecessor in our review. In it, you can swap between playing as Peter Parker and Miles Morales, and it includes expanded combat mechanics.
</item 99>

<item 100>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The second, just launched, is the wild Season of Discovery, which remixes and restructures the original WoW experience — interpolating staggered level caps,
shuffling class roles — in ways that might just change MMO design forever. WoW Classic is quietly, and paradoxically, where Blizzard is doing its most
forward-thinking work right now. —Oli Welsh

39. Fire Emblem Engage

Developer: Intelligent Systems

Where to play: Nintendo Switch

Fire Emblem Engage was designed for a very specific kind of sicko: one not particularly interested in the origin stories of a horde of teenagers, or the
politics of a bourgeoise academy, or what kind of tea a teacher prefers, but instead one obsessed with the endless minutiae of combat stats, weapon loadouts,
and team composition. I know this because I am one such sicko.

If you’ve read any of my reviews or essays on Polygon, then you know I prefer strategy games that can get out of their own way.
</item 100>
=== END ITEM id=b3619a8709df8325 ===
