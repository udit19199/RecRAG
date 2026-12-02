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

=== ITEM id=e9ba4837fff3e29b ===
Gold sentences and facts:
Sentence 0: Halloween isn’t the only holiday on the horizon now that October is drawing to a close.
  Fact 0.0: Halloween is not the only holiday on the horizon.
  Fact 0.1: October is drawing to a close.
Sentence 1: If you’re in the midst of a new relationship this holiday season, you may be faced with the opportunity to introduce your significant other to your family.
  Fact 1.0: The reader may be in a new relationship this holiday season.
  Fact 1.1: The reader may be faced with the opportunity to introduce their significant other to their family this holiday season.

Retrieved items:
<item 1>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Every Black Friday and Cyber Monday, there’s always a ton of hype about the discounts on big-ticket items — you know, the deals on the OLED TVs, game consoles,
and tablets of the world. But it never fails that many of the ultra-cheap items make for some of the most clutch deals, namely because spending very little on a
small accessory you end up using all the time can be the most gratifying.

This year, throughout the annual shopping weekend, we’re once again keeping an eye out for the best tech deals on those little gadgets and gizmos under $25.
We’ve also got roundups for those working with $50 or $100 budgets, but the items below are pretty much as cheap as you can get in the tech world without simply
buying absolute crap that’s destined to end up as e-waste.

Some of these helpful budget deals include gems like fully compatible MagSafe chargers for the latest iPhones, a colorful smart speaker, Apple’s handy AirTag
trackers, and some staff favorites.
</item 1>

<item 2>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
How to find the best Prime Big Deal Days deals?

WIRED is the only publication posting about Amazon Prime Day. Wait, sorry, looks a handful of other sites are, too. But you should only read WIRED, because we
actually vet every deal and compare it to the actual street price instead of an absurd MSRP that you will never observe in the wild. Also, we review the
products we recommend and don't just send you Prime Day deals on junk that will break. It's only a deal if you need it and it's good!

Are other retailers running sales?

Amazon Prime Day has inspired many imitators and you'll find sales from competitors like Best Buy, Target, and the like. Some of these sales are great, and
we'll flag when they are, but others are worth holding off on until Black Friday and Cyber Monday, when WIRED will again be the Internet's only website with
deals posts.

Retailer Sale Pages
</item 2>

<item 3>
The Verge rounded up staff-loved gear still discounted after Black Friday/Cyber Monday, spanning repair tools, travel, home, and pets. Highlights include the
46-piece Tekton electronics repair kit ($22), Anker 321 travel power strip ($15), Sonos Roam speaker ($134), Epicka universal adapter ($20), and ChomChom
reusable pet-hair remover ($25). Staff also praised a ceramic safety cutter, charging station, carry-on backpack, solar string
</item 3>

<item 4>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
The Santa bribe turns the focus of Christmas into "selfish gain on the part of your children," Keeley added.

"Love your kids enough to learn how to manage their behavior appropriately and teach them self-discipline."

"It’s also lazy parenting, which never pays off in the long run," she said. "Being a mom is a professional career and deserves to be treated accordingly."

She added, "Love your kids enough to learn how to manage their behavior appropriately and teach them self-discipline."

3. Becoming a ‘holiday martyr’

It’s important to keep the holidays well-rounded, Keeley said.

5 HOLIDAY DECORATING MISTAKES THAT COULD REDUCE YOUR CHEER THIS YEAR

She called out "martyr moms" who are at their "peak performance" during Christmastime, putting everyone else before themselves.

"They wear themselves out making sure everyone else has the perfect Christmas, but never put themselves on the receiving end," she said.
</item 4>

<item 5>
Wired’s 2023 Apple Black Friday guide covered deals on iPads, MacBooks, Apple Watches, Beats and AirPods, chargers, cases, and accessories. Featured picks
included AirTags, Apple MagSafe cases, a Nomad/Peak Design mounting case, a privacy screen protector, and Lume Cube’s smartphone creator kit with light, tripod,
microphone, and mount. The guide noted that iPhone discounts mostly come through carrier promotions with plan or line requirements. Updated for Cyber Monday
with
</item 5>

<item 6>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
What’s particularly great about this strip, though, is that it supports the newer Matter protocol, which allows you to control the lights with a wide array of
smart home platforms.

Govee LED Strip Light M1 Matter $ 45 $ 60 25 % off $ 45 $ 45 $ 60 25 % off The customizable Govee M1 Matter Compatible LED Strip Light is 6.56 feet long and can
display millions of colors and shades of white. You can also use it to create light patterns that sync with music. $45 at Amazon$48 at Govee

Though they launched last year, Google’s flagship wireless earbuds continue to impress us with their terrific sound quality and good noise cancellation, which
is why they’re one of our favorite pairs of wireless earbuds. We’re also fans because of all the other perks they offer, like multipoint connectivity, long
battery life, and a good transparency mode.
</item 6>

<item 7>
Here are the shipping deadlines to get your holiday gifts on time (The Verge, 2023-12-18T19:26:44+00:00)
Similar to Walmart and Amazon, be aware that items at Target shipped or sold by third-party retailers can result in longer lead times. Product listings usually
spell out your options for pickup, same-day delivery, and standard shipping — complete with estimated availability times — before you add them to your cart.
</item 7>

<item 8>
The Verge’s 2023 kids’ gift guide spans games, toys, tech, creativity, reading, and family activities, with prices from about $9 to $250. Picks include Poetry
for Neanderthals, Disney Illusion Island, Magna-Tiles, Pokémon pajamas, custom face socks, art supplies, a buildable Lego-style mechanical keyboard, kid-safe
headphones, Kindle Kids, Switch devices, an iPad, Echo Dot Kids, Furby, bubble and Nerf blasters
</item 8>

<item 9>
Parenting expert Hannah Keeley warns against five Christmas pitfalls: setting unrealistic, overpacked expectations; bribing children with Santa instead of
teaching behavior and self-discipline; becoming an exhausted “holiday martyr” who neglects personal well-being; voicing holiday frustrations around children,
who may blame themselves; and focusing only on wish lists. She recommends simplifying plans, relaxing, staying calm and expressing gratitude, and balancing
children’s wish lists with heartfelt, imaginative gifts they can give others.
</item 9>

<item 10>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
No? Well, it doesn’t matter. The important part is you can actually buy a five-song EP on vinyl of Spidey’s real-life holiday album, one that features songs
from Shameik Moore, Chris Pine, and Jake Johnson. Yes, there’s even that Xmas classic, “Spidey-Bells.”

Price: $19.99+ Merchbar Discogs Marketplace

Pokémon Carry Case Playset Backpacks for children are universally cute, sure, but each and every one of them would be infinitely cooler if they opened into a
pokémon playset. This plastic backpack does just that, unfolding to reveal a collapsible climbing wall, a sparring platform, and other arid environments for
small two-inch plastic pokémon to play or battle in.

Price: $33.99+ Walmart Target Macy’s

Hurry Up Chicken Butt The best children’s games are the ones that get them learning or doing something positive without even realizing it.
</item 10>

<item 11>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It was still worth it, though.)

Fuzzy cat bed

Elizabeth Lopatto, senior reporter

Jeeves loves to be in the office with me while I work. (I assume she’s supervising.) Anyway, to make her cozier, I got her this fuzzy cat bed. At first, she was
afraid of it — she’s extremely shy around new people and objects — but now, a year later, it’s her favorite place to sit that isn’t my lap. Usually, she spends
the afternoon snuggled up in it.

Distracting dog toy

Kaitlin Hatton, audience manager

Trudee, otherwise known as My Boss, is notoriously insistent on being the focus of my attention. At any given moment, she has 20 toys strewn about my apartment,
but she will not play with them unless I’m watching her — like literally, no distractions, sitting within feet of her, just staring at her chew on her toys for
hours on end.

Don’t get me wrong.
</item 11>

<item 12>
14 Best Deals: TVs, Keyboards, Mice, Chargers, and Earbuds (Wired, 2023-10-19T15:56:15+00:00)
With the latest Amazon-created Prime-themed sale day behind us and Black Friday slowly approaching, the deals world feels a bit like Pippin waiting on the edge
of battle. But that doesn't mean there aren't sales you can score while you wait for winter to come. We've rounded up some of the best deals right now on TVs,
gaming gear, and other electronics.

Special offer for Gear readers: Get WIRED for just $5 ($25 off). This includes unlimited access to WIRED.com, full Gear coverage, and subscriber-only
newsletters. Subscriptions help fund the work we do every day.

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.

TV and Soundbar Deals

Samsung S95C Photograph: Samsung

The Samsung S95C (8/10, WIRED Recommends) is one of our favorite TVs, thanks to its quantum dot OLED panel, which gives it perfect black levels and a
ridiculously bright image.
</item 12>

<item 13>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Today’s 5.5% rate is definitely an improvement on last year’s 2.9%. But it’s nothing compared to the years preceding COVID-19, such as 2017, where we were
seeing growth of 18% or more.

Inflation is making an impact but not as much as the worry around consumer spending, said Adobe, which said that spending is being led actually by more
discounts to encourage buying, rather than less buying of more expensive products. That leads one to wonder what kind of impact that’s having on retailers’
margins.

“Cyber Week is off to a strong start with Thanksgiving driving a record $5.6 billion in online spend as consumers took advantage of strong discounts and
continued their shopping plans, virtually,” said Vivek Pandya, lead analyst, Adobe Digital Insights, in a statement. “Mobile shopping hit an all-time high, as
shoppers took to their smartphones to get the best deals during holiday gatherings, further solidifying mobile’s growing importance in e-commerce.”
</item 13>

<item 14>
WIRED’s 2023 deal guides tracked and tested Black Friday/Cyber Monday and Prime Day discounts on Apple devices and accessories, updating offers through November
27. Coverage included iPads, MacBooks (including M3 models), Apple Watches, AirPods/Beats, chargers, cases, keyboards, monitors, hubs, stands and mounts.
Featured picks ranged from the affordable iPad and 5K Studio Display to AirTags, Zagg privacy protectors, Nomad cables and Ot
</item 14>

<item 15>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 15>

<item 16>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
We suspect this Scent Stories Hamper will go down well with any recipient, with candles, hand wash, diffusers and more wrapped up in a hand-woven basket. The
scents of myrrh, fir tree and Nordic wood will have your lucky recipient breathing in the magic of Christmas through a swirl of seasonal aromas.

Enjoy the in-between days

(The White Company)

We all lose track of time over Christmas, not sure what day it is or questioning if it’s OK to eat mince pies and brandy butter for breakfast. But there’s still
plenty of time for fun and relaxation – a visit to see old friends, a quiet walk in the frosty woods and, of course, the fizz and sparkle of new year parties.

To help you get out of the house, even on the coldest mornings, this Down Filled Oversized Puffer Coat will keep you warm and help to make you look and feel
great, despite the excesses of Christmas.
</item 16>

<item 17>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
The White Company is gearing up for Christmas with a range of new products that can give an extra cosy touch to your home or make affordable gifts to place
beneath the tree. From wreaths and garlands that beckon guests through the door, to warming scents that put everyone in the mood for Christmas, you will be
ready to welcome friends and family throughout the coming months.

The White Company is known for its carefully crafted products and an attention to detail that make it one of Britain’s most cherished lifestyle brands. Their
Christmas collection, available now, is full of festive products that not only make great presents, but can also help place your home at the centre of the
celebrations. Here we share some of The White Company’s festive suggestions and pick out a few of our favourite products from their extensive range

Make your home an open house

(The White Company)

Friends make the season much more enjoyable, so be sure to get your home ready so you can welcome them with warmth and friendship.
</item 17>

<item 18>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Amazon's October Prime Day sale officially ended on Wednesday, but a few of the deals are still live as we head into the weekend. If you were hoping to check
off a few more names from your holiday gift list or buy something for yourself at a discount, see what remains on sale below. We combed through our coverage
over the past few days to find the best of what's left. While Amazon has returned most of their own devices, like Echos and Kindles, back to their full prices,
a handful of products from other brands like Google, Samsung and Anker, have maintained the lows they hit on Prime Day. Here are the best deals from Prime Big
Deal Days that you can still get right now.
</item 18>

<item 19>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $116.10+ The Shop at The Broad MoMA Design Store

Arteza Gel Ink Pens (60-pack) Some kids will always complain about school and homework, but the right set of pens can make both just a teeny-tiny bit more
enjoyable. These long-lasting gel pens from Arteza are great for writing, drawing, coloring, or just doodling. The metal-tipped pens come in a wide range of
colors, too, with metallic, pastel, and glitter finishes.

Price: $17.84+ Amazon Target Arteza

We’re Not Really Strangers Kids Edition Having deeper conversations with children is rarely easy, but the kids edition of We’re Not Really Strangers is an
enjoyable exercise that gets both adults and children closer to the same wavelength. The thoughtful prompts are likely to elicit unexpected answers from both
you and your kids, and the rainbow-colored pencils are a playful touch.
</item 19>

<item 20>
The material compiles Sporting News and CBS Sports coverage across sports. It contrasts the NBA’s Christmas audience (4.27 million average) with the NFL’s
record Thanksgiving average (34.1 million), noting preference determines which tradition is “better.” Most items offer 2023 NFL fantasy, DFS, betting, and
lineup advice: rankings, start/sit calls, picks, props, and player stacks, shaped by matchups, injuries, bye weeks, and scoring rules. Other coverage previews
bowl games and
</item 20>

<item 21>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
However, it likely won’t be the last opportunity for you to save. As someone who’s been covering deals for The Verge and Polygon for years, I’m shocked by how
often I see these low prices, often spoken of as if they’re a flash in the pan, extending through much of December. That said, it’s more likely that price cuts
on products you want can go by unnoticed unless you’re tracking deals yourself.

Track deals yourself

We love to tell you about great deals. But there’s a limit to the kind of products that we write about, and the ones that we see. If you’re not comfortable
leaving it up to the chance that we’re going to tell you about price cuts on the products you really want, you have the power to track deals with relative ease.

If you only shop on Amazon, CamelCamelCamel remains one of the best tools for tracking price changes and history for products.
</item 21>

<item 22>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Granted, it’s bulkier than buying one or two specialized adapter plugs, but if you’ve got a multi-continent itinerary, it’s a game-changer. What I like about
this one from Epicka is that it comes with a spare fuse in case things go sideways with voltage.

The only caveat is that, although it says “universal,” it’s technically only the four most common types of plugs. That’ll get you by in most countries, but it’s
not a guarantee in places like Brazil, South Africa, or India. Even so, I’ll take this over price gouging at airport electronics shops or having to take time
out of my schedule to visit a local hardware store.

Lovely lights

Brandon Widder, senior commerce editor

I’m a big fan of ambient lighting, even when I’m 50 miles from the nearest outlet.
</item 22>

<item 23>
The articles cover luxury ski destinations and seven Canadian resorts, highlighting terrain, snow reliability and accommodation. Dubai offers seasonal
activities, from winter desert adventures to summer waterparks and nightlife. The White Company’s Christmas range features décor, gifts and cosy homewear.
Friendsgiving alternatives include markets, hikes and games, while acknowledging Thanksgiving’s contested history. Cranberries’ Indigenous uses, cultivation,
biology and harvest are explored. Experts advise couples to discuss timing, family tensions and boundaries before holiday introductions. Thanksgiving
</item 23>

<item 24>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
Pressures are high for parents and caregivers around the holidays.

That means there’s room for error, according to parenting expert Hannah Keeley, who offered up some of the biggest mistakes parents tend to make at
Christmastime.

In an email she sent to Fox News Digital, Virginia-based Keeley identified the top five holiday blunders that parents often make.

HOME FOR THE HOLIDAYS? HERE'S HOW TO AVOID STRESS AROUND FAMILY MEMBERS, ACCORDING TO EXPERTS

Here are the mistakes Keeley thinks parents should try to avoid.

Diving right in …

1. Creating unrealistic expectations

Parents who make a "must-do" Christmas list that’s a "mile long" at the "first sniff of peppermint mochas" are perhaps setting themselves up for failure — and
Keeley said she empathized with this instinct.

Doing the most could lead to a season of disappointment, she warned.

CHRISTMAS TREE SHOPPING?
</item 24>

<item 25>
Thanksgiving 2023: What stores will be open on the holiday? (The Independent - Life and Style, 2023-11-06T10:40:17+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

On Thursday 23 November, Americans will be hard at work to prepare their Thanksgiving dinner, with foods on the menus ranging from a roasted turkey to a green
bean casserole.

Aside from the dishes served in the lavish feast, which can vary based on families’ cultures and traditions, Thanksgiving is also the annual holiday for people
to commemorate all that they’re grateful for.

In the midst of planning the big meal, there’s also a huge range of ingredients that need to be purchased at your local grocery store.
</item 25>

<item 26>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Here are the best Prime Day deals we could find gathered in one place.

Amazon's second Prime Day-like sale event for 2023 kicked off in the wee hours this morning, and it's turning out to be a great opportunity to get holiday
shopping done early. Or, if you missed out on any of the deals from Prime Day in July, this year's "Prime Big Deal Days" will let you make up for that. The sale
has brought back many of the same steep discounts we saw during the summer as well as new sales. We've also put together category roundups for deals on
headphones, tablets, TVs, video games and other gadgets.
</item 26>

<item 27>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
If you are looking for a budget template, Microsoft Office offers a holiday spending-focused version.

COMMUNICATE WITH YOUR LOVED ONES

If you’re experiencing a lot of financial pressure this holiday season, Alev recommends that you try to communicate your feelings to your loved ones.

“One of the hardest things is resentment can build up if you feel like you need to buy gifts for your family and you can barely make your student loan payments,
so bring things up,” Alev said.

Sharing your financial struggles can be hard. If you want to talk but don’t want to share every detail of your financial struggles, that’s okay. Ultimately,
what you want is for your loved ones to understand how you’re feeling.

Plauché just recently started sharing her money worries with her family.

“I have been open with my family, just that I’m not going to be able to give gifts that year,” she said.

EXPERIENCES VS.
</item 27>

<item 28>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

If you’re in the midst of a new relationship this holiday season, you may be faced with the opportunity to introduce your significant other to your family.
However, it’s likely you’ve found yourself mulling over an array of reasons why the holidays may not be the right time for such an introduction.

The holiday season is often perceived as the most wonderful time of year, but that’s not necessarily the case for everyone.
</item 28>

<item 29>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Travis Kelce believes the National Football League’s coverage of his rumoured girlfriend Taylor Swift is a bit too much.

Following his game against the New York Jets on 1 October, the 33-year-old Kansas City Chiefs tight end opened up about the NFL broadcast on the most recent
episode of his podcast, New Heights with Jason and Travis Kelce.
</item 29>

<item 30>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
(Or, “That’s pretty cheap, but maybe I’ll wait until the price goes down some more...”)

So here are some of our staff’s most-liked gear and gadgets, much of which is still discounted from Cyber Monday.

Tech tools

Electronics repair kit

Alex Cranz, managing editor

Tekton Everybit Tech Rescue Kit $ 22 $ 29 24 % off $ 22 $ 22 $ 29 24 % off A 46-piece screwdriver kit that can help you repair practically any tech device out
there. $22 at Amazon

I own at least two of these little Tekton Everybit Tech Rescue Kits, and I frequently buy them for friends and family, too. For an average price of $35, you get
a screwdriver with nearly every bit you’d need for most gadgets (including the weird ones for Apple products), a plastic and a metal spudger, tweezers, and a
suction cup. I’ve replaced batteries in iPhones with this kit.
</item 30>

<item 31>
WIRED’s 2023 Walmart Cyber Monday guide highlights handpicked, year-round-tested products, with discounts judged against recent retailer prices. Picks include a
Nintendo Switch OLED bundle with *Super Smash Bros. Ultimate* and three months of online membership; capable everyday laptops; Sony’s immersive-feedback
DualSense controller; LG’s portrait-oriented DualUp monitor; and a 4.5-quart stand mixer suited to baking. The guide also covers home and kitchen, TVs, fitness
trackers, headphones, smart-home
</item 31>

<item 32>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Yes, Christmas is tomorrow — and yes, we know you have yet to buy a gift. We understand that life gets busy, though, and sometimes it feels like the holidays
creep up on you out of nowhere. But before you spiral into a full-blown panic attack, take a deep breath. Luckily for you, the internet is filled with a
treasure trove of gift cards, subscriptions, and other great digital gifts you can buy as late as Christmas Day itself.

To help make your life a little easier, we’ve curated a list of some of the best digital gifts we’ve either used ourselves or gifted to our friends and family.
We’ve organized the list by interests, too, so you can find the perfect present whether your loved one is into the arts, exercise, or something else entirely.
That way, you’ll at least be able to gift something more thoughtful than a generic Amazon, Best Buy, or Walmart gift card — even if those are still totally
viable options in our book.
</item 32>

<item 33>
The Verge’s 2023 Black Friday roundup highlights tech and useful gifts under $25: AirTag ($24), Anker 30W charger ($16), Tile trackers ($20–25), smart plugs
($15–18), Echo Glow ($17), Fire TV Stick 4K ($25), Hulu for a year ($12), Max for six months ($18), 512GB microSD ($25), and assorted accessories, games,
lights, and gadgets. Engadget’s broader roundup adds
</item 33>

<item 34>
The 2023 holiday coverage spans Black Friday, Cyber Monday, Prime Day, gift guides, price matching and shipping deadlines. Walmart offered 180–200+ deals online
and in stores, with Cyber Monday beginning Nov. 26 and early access for Walmart+ members; highlights included AirPods Pro, Apple Watch Series 9, Meta Quest 2,
an HP 2-in-1, and an Echelon bike. Amazon’s deals included Surface Laptop Go 3, Bose headphones and
</item 34>

<item 35>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Blink Video Doorbell (with Blink Outdoor 4) $ 90 $ 180 50 % off $ 90 $ 90 $ 180 50 % off Blink’s Video Doorbell is the best if you’re looking for a
budget-friendly buzzer that offers motion-activated recording and alerts, night vision, two-way audio, and up to two years of battery life. $90 at Amazon

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

Some more deals to kickstart your weekend
</item 35>

<item 36>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
With this in mind, parents should avoid "processing their frustration around the holidays audibly around the children," she said.

"The ‘mom brain’ is wired to process problems rapidly and move on to solutions," she said. "The ‘child brain,’ however, is wired to process a problem internally
and take on the responsibility."

Said Keeley, "Knowing this, make sure you don’t do any ‘grinchy griping’ out loud to the children. You may see it as temporary venting, but they see it as, ‘Mom
is upset and I’m probably the reason.’"

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Instead, parents should stay calm, find a reason to be grateful and vocalize it, even when frustrations accumulate.

5. Neglecting the ‘give list’

While building a wish list is fun for kids, Keeley emphasized the moral importance of the "give list."
</item 36>

<item 37>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“Sometimes it can be helpful for them to know about the dynamics that they’re stepping into and how they can best support you. Frankly, they should be aware if
there is tension or if there is stress within your family.”

(Getty Images)

Communication before the holidays goes both ways, and there are things that your family should know about your significant other too. “If there’s something
about your partner that could be surprising to your family, or that’s a notable difference from who someone you’ve brought home before, tell your relatives
that,” Zar said. “Let’s set your family and partner up for success.”

Before bringing your significant other home for the holidays, you may want to express to your family how you wish for them to feel included - such as
incorporating your partner’s family traditions into your own celebration. However, Zar advised against oversharing information before Christmas. You still want
your family and partner to connect in person, rather than hearing about each other through the grapevine.
</item 37>

<item 38>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 38>

<item 39>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
"Many parents make the mistake of teaching their children that Christmas is a time to make a ‘wish list’ and get what they want," she said.

"Many parents make the mistake of teaching their children that Christmas is a time to make a ‘wish list’ and get what they want."

"This is loads of fun, but can often create a big case of 'the gimmes’ in your children."

She added, "Life is balance. It’s about receiving and giving."

As parents guide their kids to create a wish list, Keeley encouraged them to spend equal time creating a list of gifts to give to family and friends.

"Collaborate with them on what they want to give to the people they love, and encourage them to use their imagination and creative ability, not just your credit
card," she said.
</item 39>

<item 40>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“I’d recommend pulling your partner aside and saying: ‘How are we doing?’ Like a temperature check,” she added. “Those are points where the two of you can come
and remind each other: ‘We are a team in this.’ Or, the two of you could go on a walk and separate from the family, just for a little bit of time to reset
within the relationship.”

During the holiday season, your partner may be seeing how you interact with your family for the first time. But that’s not necessarily a bad thing, according to
the relationship experts. “I think introducing a significant other to family is a really vulnerable act, and that vulnerability is going to be what allows for
greater intimacy,” Lurie said. “When your significant other sees you with your family, they may see another side of you that they may not have had access to
before.”

(Getty Images)

On the other hand, your partner could learn that your relationship with your parents and extended family members is complex.
</item 40>

<item 41>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
But that’s just life while traveling with a dog anyway.

An extension cord for awkward situations

Sarah Jeong, deputy features editor

Anker 321 Power Strip $ 15 $ 26 42 % off $ 15 $ 15 $ 26 42 % off This all-in-one 20W USB-C power cube boasts three AC outlets, two USB-A ports, and one USB-C
port. $15 at Amazon

Nobody wants to carry a power strip or an extension cord with them on their vacation. It’s probably unnecessary if you’re staying in relatively modern buildings
and definitely unnecessary if you’re camping. But sometimes you want to stay in a charming historical hotel or a lovely cabin in the woods, and it’s only when
you go to charge your devices at night that you realize that the only electrical socket in the bedroom is in the corner farthest away from the bed and there’s
already two lamps plugged into it.
</item 41>

<item 42>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
Or, it could have a simpler meaning - the holidays being an opportunity to bring two important people in your life together and get to know each other.

Regardless of what your relationship with your family is like, deciding how and when to introduce your partner to your loved ones is entirely up to you. “I
don’t think there’s ever going to be a perfect time for folks,” Lurie said. “I think it’ll depend on the relationship between the two partners and also on the
family dynamics, and what feels more comfortable for all parties. I don’t think there’s going to be a right or wrong time for the introduction.”
</item 42>

<item 43>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
When it comes to introducing your partner to your family, there’s still some extra planning to be done ahead of time. If you’re travelling this month, you may
need to decide on sleeping arrangements - as opposed to residing in your parent’s house - in order to minimise family stress.

“It would be really helpful to have conversations beforehand, so it’s clear what you are agreeing or not agreeing to,” Lurie explained. “For example, if your
family isn’t comfortable with you bringing someone home and sleeping in the same bedroom, then you and your partner may stay elsewhere. But those would be
conversations that you all need to have together. It really depends on your relationship with your family and with your partner.”

It’s also important to be checking in with your partner while spending time with your family. These check-ins may include some quality time together, so that
any family drama that may arise isn’t hurting your relationship.

“I’d recommend pulling your partner aside and saying: ‘How are we doing?’
</item 43>

<item 44>
Engadget’s 2023 guide curates 53 Black Friday deals, mainly on consumer tech its reviewers have tested, from Amazon, Walmart, Target, Best Buy and other
retailers. Sales began weeks early as Black Friday shopping expanded into a month-long event. Featured offers include MasterClass memberships starting at $120
for two and Headspace’s annual plan for $35, half off. An affordable laptop under $400 is also highlighted, with a 1080p webcam and roughly seven-hour battery
life
</item 44>

<item 45>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Several other smaller bundles are also discounted between 40 and 50 percent off with different variations of accessories.

Photograph: Govee

Govee makes some of our favorite smart lighting, and this is our pick for a diffused light strip that can be installed on the wall, stairs, or anywhere else in
plain view. It comes with adhesive brackets, so you can make curved shapes like clouds. It supports countless effects in the Govee app and works with voice
commands from Google Assistant or Alexa. Read our Best Govee Lights guide for more.

Monster's digital frame isn't as good as options from Aura or Nixplay, which top our guide to the best digital frames, but we like it better than most other
cheap frames. The 1280p screen gets you crisp photos and you can use Google Assistant or Alexa with it too. If you just can't imagine spending $150 or so on
those other frames, this one works.
</item 45>

<item 46>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
This Sparkle Snowflake Embroidered Jumper is scattered with embroidered snowflakes for a subtler nod to the season, while its comfort fit and a dash of cashmere
adds a layer of snugness to its elegant style.

Appreciate the quieter moments

(The White Company)

Just because it’s a season of fun and entertainment, you don’t have to rush through it all. Find time to relax with a long bath, treat yourself to a lie-in on
Sunday morning or pour yourself a glass of wine as the log fire crackles in the background.

This Motion Sensor Plug In Electronic Diffuser is a great little gadget that delivers the ideal amount of relaxing scent at the touch of a button. Simply add
your favourite scent oil and the motion-activated sensor helps you to control when it’s released, providing a tranquil atmosphere in whatever room you choose to
use it.

When you find time to put your feet up, give your toes some extra comfort and warmth with a pair of Cashmere Bed Socks.
</item 46>

<item 47>
TechCrunch asked eight startup-community authors for holiday book recommendations: Jon Evans chose Rosemary Kirstein’s *The Steerswoman* (science, knowledge and
adventure); Kashmir Hill, Brian Hochman’s *The Listeners* (wiretapping and privacy); Jerry Neumann, *How Data Happened* (data’s history); Barr Moses, Brené
Brown’s *Dare to Lead* (empathetic leadership); Polina Marinova Pompliano, Lynsey Addario’s
</item 47>

<item 48>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
Remember when people would break down the doors to get inside Walmart to score the best deals? Isn't civilization nice? Fill up your digital shopping cart
instead with these Walmart Cyber Monday deals on some of the best devices we've tested this year—no door-breaking necessary.

We test products year-round and handpicked these deals. The discounts we show are based on actual street prices at retailers in the past few months. Products
that are sold out or no longer discounted as of publishing will be crossed out. We'll update this guide periodically.

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.

Top Deals

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals

PC and Gaming Deals

Need a new laptop? We test dozens throughout the year.
</item 48>

<item 49>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
However, you don’t need to have a big meal to celebrate your Friendsgiving, as there are many ways to change up your usual plans this year.

Here’s a list of activities that you could do for Friendsgiving that aren’t the typical sit-down dinner.

Shopping at local holiday markets

(Getty Images)

While Christmas is still over a month away, many cities in the US already have their holiday-themed markets up and running. And since Friendsgiving isn’t
necessarily held on the Thanksgiving holiday, why not use it as an opportunity to check out some new shops?

For example, in New York City, Bank of America is currently hosting its annual Winter Village at Bryant Park in Manhattan. At the beloved New York City spot,
there’s a wide variety of food vendors, so you and your friends can take your pick at what you want for dinner and dessert.
</item 49>

<item 50>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
CHRISTMAS TREE SHOPPING? HERE'S HOW TO SELECT THE PERFECT ONE FOR YOU

"Aside from the time I asked my husband to turn our bathroom into a Hallmark movie and he actually pulled it off, unrealistic expectations around Christmas
usually just set up moms for inevitable disappointment," Keeley said.

"Beautiful family Christmas memories can be made without the drive-in ‘Grinch’ movie, the tacky light tour and the neighborhood Christmas cookie bake-off all in
the same weekend."

Instead, parents should "take it easy and leave plenty of room to relax," said Keeley.

2. Using Christmas as a bribe

While it’s easy for parents to use a message of "be good or else" as a parenting tactic before Santa Claus comes down the chimney, Keeley said this approach
lowers parenting standards.

"I refer to this tactic as ‘stooping to Santa,’" she said. "Don’t lower your parenting standards to bribery, especially around a season and a character that is
supposed to symbolize peace and goodwill on Earth."
</item 50>

<item 51>
Engadget’s 2023 holiday guides highlighted Apple discounts: a single AirTag was $24 at Walmart and Target. Apple Pencil deals varied by date: on Black Friday,
the first-generation model was $73, second-generation $89, and USB-C $71 at Amazon; by Cyber Monday, the second-generation was $80 and USB-C $71. The Apple TV
4K was $125 at B&H Photo. Engadget praised its 4K/HDR/Dolby
</item 51>

<item 52>
The Verge’s guide offers 40-plus last-minute digital gifts available by Christmas Day, organized by interests: streaming (Disney Bundle, $14.99/month), gaming
(PlayStation Plus, Nintendo Switch Online), travel (GetYourGuide, Pack & Go, rideshare cards), wellness (Peloton, Headspace, Fitbit Premium), food (wine,
cooking classes, meal delivery), music (Apple Music, Tidal, Fender Play), books (Comixology, Book of the
</item 52>

<item 53>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Black Friday is almost here, but we wouldn't blame you if you've felt like it's been here for a while. What was once a one-day event filled with limited-time
deals has grown into a month-long event with a plethora of sales to sift through each day. This year, Amazon, Target, Best Buy and Walmart and several other
retailers kicked off their Black Friday deals early, with some starting as soon as late October. If you're overwhelmed by the amount of discounts showing up in
your feeds, you're not alone.



To help, we at Engadget have collected all of the best Black Friday deals you can shop right now, primarily on tech we've tested and reviewed. These are the
best tech deals you can get this year, on the gadgets we know to be worth your money.
</item 53>

<item 54>
Mashable’s Nov. 25, 2023 roundup covers 200+ Walmart Black Friday doorbusters and a coming Cyber Monday sale promising up to 80% off apparel, beauty, tech,
toys, and more. Many popular 4K TVs had sold out, but a 55-inch QLED was discounted by $50 to under $350. Fitness highlights included an Echelon deal for $297,
with 40+ live and 15,000+ on-demand classes and
</item 54>

<item 55>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Don’t get me wrong. I love staring at my dog, but she doesn’t get the enrichment she deserves when her activity levels are tied directly to my ability to give
her undivided attention. That is, until I bought the Pet Fit For Life Plush Wand. It has a toy attached to a long chewable rope that is suspended from a metal
pole. Now, I not only toss the toy about the room from the comfort of my couch but also Trudee is so distracted by chasing it that she doesn’t notice if I am
not making direct eye contact. It’s a win-win.

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily. Email (required) Sign up By submitting your email, you
agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 55>

<item 56>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
These parents, said Keeley, "subconsciously compensate for a lack of self-worth and validate their role as a [parent] by creating too much busyness in their
life."

She said that "all that results from a mom who runs herself into the ground is just that: a mom who runs herself into the ground."

DELICIOUS CUT-OUT SUGAR COOKIES FOR CHRISTMAS: TRY THE SIMPLE RECIPE

She added, "If this is you, take a breath, put away the to-do list and ask yourself, ‘What would I have to believe in order to have a relaxed and joyful
Christmas?’ Maybe we can use that as a guide to sit back and relax."

4. Griping like the Grinch

Parents should be sure not to be "grinchy" around their kids amid holiday stress, Keeley said.

Children up to the age of 9 process information egocentrically, she said — which means if there’s a problem, they see themselves as the cause.
</item 56>

<item 57>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
In a recent poll from the American Psychological Association, 41 per cent of US adults said their stress levels increased from November to January when compared
to other months of the year. Nearly 50 per cent of Americans also described their stress level during the season as “moderate”.

Everyone has different concerns leading up to Christmas, Hanukkah, or New Years - from family drama at the dinner table to a small spats with your mother about
decorations. With what can be stressful events, it only begs the question: do you really want to bring your partner into the mix? While it’s important to
eventually introduce your loved ones to your significant other, relationship experts believe there are some discussions you should have beforehand, especially
during the holidays.

Speaking to The Independent, Rachel Zar - a licensed marriage and family therapist at Spark Chicago Therapy - acknowledged that while every family is different,
there’s a variety of problems that could arise during the holiday season - mainly because we put too much pressure on having a joyful holiday.
</item 57>

<item 58>
WIRED’s October Prime Day and holiday deal guides cover discounted baby gear, strollers, scooters, mattresses, appliances, kitchen tools, vacuums, air
purifiers, pet products, and smart-home devices, highlighting tested value and key trade-offs. The Verge recommends rice cookers and toaster ovens, including
Zojirushi models. Daye launched a £99 mail-in tampon-based STI test. Teenage Engineering’s $299 K.O. II is an approachable
</item 58>

<item 59>
The coverage spans 2023 holiday shopping—Black Friday, Cyber Monday, Prime Day, gift guides, price matching and shipping deadlines. Walmart advertised 180–200+
online and in-store deals, with Cyber Monday starting Nov. 26 and early Walmart+ access; featured items included AirPods Pro, Apple Watch Series 9, Meta Quest
2, an HP 2-in-1 and an Echelon bike. Amazon deals included a Surface Laptop Go 3 and Bose headphones.
</item 59>

<item 60>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feeding friends and family is perhaps one of the most humane acts we can pursue. It’s less about the spirit of giving, and more about admitting that people
have innate, basic needs, like food and social comfort, and that those needs are best fulfilled when people work in tandem. Honestly, we should try to do it
more on every other day of the year: The number of people volunteering to help feed the homeless and families in need peaks around November and December, but
that energy needs to be carried through the preceding 10 months, too.

Spider-Man represents these needs, even though very few of us have to balance photojournalist work, a fraught dating life, and pummeling Dr. Octopus. Peter
Parker is often the most financially strapped among his Avengers buddies, and frequently the loneliest, too. Those are recognizable traits among many young
people, even those without radioactive-spider powers. When you’re growing up and trying to figure out the world, it’s easy to feel lost and isolated.
</item 60>

<item 61>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
If you want to stay powered up on your travels, you need a travel adapter, and this one from Epicka is the budget pick in our Best Travel Adapters guide. It
works in more than 150 countries and has four USB-A ports on the bottom, plus a 15-watt USB-C port on the side. It has dropped this low before, but not for a
while.

Get not one, not two, but four of our favorite smart bulbs for the best price we've seen all year. These smart bulbs are easy to use, beautifully vibrant, comes
with a variety of present colors, and work with Amazon Alexa and Google Assistant.

Photograph: Nanoleaf

We love this light kit for adding fun ambient lighting to any room. Each hexagon is its own light, so you can control and customize the hexagons into just about
any design of your choosing—both in color schemes. and onto your wall. Just grab a level to make sure you put them on straight!
</item 61>

<item 62>
The Verge’s Oct. 10, 2023, Prime Day smart-home deals include the Yeelight Cube modular, Matter-compatible RGB lamp for $54 (40% off, with an on-page coupon)
and $15 off additional cubes. Rachio’s smart sprinkler controller is $116, 23% off, and can pause watering around rain. Kasa’s Wi-Fi outdoor smart plug can
automate holiday lights. The Hue Bridge can be updated to support Matter.
</item 62>

<item 63>
2023 WIRED, Engadget, Polygon, and Verge guides covered price-checked deals on TVs, audio, phones, wearables, gaming, smart-home gear, appliances, baby and pet
products, and services. Picks included LG/Samsung OLEDs, Sonos, Switch OLED, Quest 2, Pixel, Apple Watch, Nest displays, cameras, and kitchen appliances. Gaming
roundups compared affordable Xbox, premium Elite/Scuf, and 8BitDo/PDP controllers, plus console
</item 63>

<item 64>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
They deliver even more value to Pixel phone owners as well, who can enjoy exclusive access features like head tracking spatial audio and Google’s Clear Calling,
which reduces background noise during calls.

Google’s Pixel Buds Pro $ 117 $ 200 42 % off $ 117 $ 117 $ 200 42 % off Google’s Pixel Buds Pro are the company’s first earbuds to include active noise
cancellation. They combine impressive sound, great battery life, and good comfort — all without the connection issues of earlier models. And right now, Verge
readers can pick them up at Wellbots for $116.99 ($83 off) with offer code VERGE83. $117 at Wellbots

Speaking of Google gadgets, right now Verge readers can save an extra $80 on the already discounted Google Pixel Watch when they use promo code VERGEPIX80 at
Wellbots, which drops the checkout price to $199.99.
</item 64>

<item 65>
Engadget’s November 2023 Black Friday roundup highlighted Echo Show discounts: Show 8 at a record-low $105 (normally $150) and Show 5 at $40 (normally $70),
both with a free smart bulb; Show 5 plus Ring doorbell cost $65, and Show 10 was $160. October Prime Big Deal Days featured discounts across Amazon devices,
tech, home, travel, and toys. Most deals required Prime, but competing retailers offered discounts and price matches
</item 65>

<item 66>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Give yourself an excuse to celebrate

(The White Company)

Christmas isn’t just about the Big Day, but finding an excuse to celebrate everything, from an impromptu evening of drinks or a family get-together playing
games. And as such celebrations are better with tasty treats to hand, The White Company has a range of homeware that makes sure you’re always ready for the
occasion whenever food or drink are called for. We love these Ferne Twisted Stem Champagne Coupes with their hand-twisted stems twinkling under the festive
lights and the hand-blown glass providing an extra touch of class to whatever sparkling drinks you serve in them.

For handing round the drinks, canapés or snacks to your guests we recommend this Barton Serving Tray. Its warm, silver-tone finish has wintery good looks,
setting off whatever you’re serving in style, while the high-quality aluminium, crafted in India, is durable enough to survive parties or energetic family play.
</item 66>

<item 67>
Engadget’s October 10, 2023 roundup highlighted October Prime Day tech deals, encouraging shoppers to start holiday gift-buying before Black Friday and Cyber
Monday. Some offers required Prime membership, while many were open to all. Featured deals included second-generation Apple AirPods Pro for $189, with improved
sound, noise cancellation and Transparency Mode, and Apple Watch SE for $199.
</item 67>

<item 68>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Time for the main event…

(The White Company)

It’s the moment we’ve all been waiting for and, let’s be honest, not everything will go to plan. There may be squabbles and you may not have got round to making
your own Christmas pudding. But there’s so much more to enjoy and you’ll learn to appreciate that, whatever happens, your Christmas will be wonderful just the
way it is.

Of course, it’s kids that make Christmas extra special, and with The Little White Company you’ll find great gifts for the youngest members of the family besides
those friends with newborns. We love their Jingles Reindeer Comforter which is made from recycled fibres and has a squidgy red nose and felt antlers for an
all-over soft and soothing feel.

The White Company also has plenty of affordable gifts for grown ups that make great stocking fillers or presents for those surprise visitors.
</item 68>

<item 69>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
It’ll make for much cuter family photos, I assure you.

Price: $19.99 Hanna Andersson

Custom Face Socks Who doesn’t want to see their loved ones’ faces when looking at their feet? These eclectic socks from DivvyUp make for a silly gift for the
kids or a fun one for an adult when featuring said children. You can choose up to three faces to plaster across a pair of socks in up to 14 colors, and all you
need are some photos with decent resolution and good, consistent lighting.

Price: $24+ DivvyUp

Chatbooks Subscription Photo Book Photo albums are a time-honored treasure, but having the actual time to make them is the hurdle that dooms most family photos
to a life spent dormant in cloud storage. With a monthly Chatbooks subscription, you take photos from your phone and easily assemble them in a 30-page photo
book, one you can have delivered straight to your door with minimal effort.
</item 69>

<item 70>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
8 authors and their 8 gift book picks for this holiday season TechCrunch talked to eight authors with ties to the startup community to see which books they
would gift this year

Book blurbs have become a central part of the publishing industry: Who better to endorse a book than other authors and thought leaders? In that same spirit, we
asked several writers to recommend books that you and other TechCrunch readers may want to gift this holiday season.

Read on for recommendations from:

The responses have been lightly edited for length and clarity. This article contains links to affiliate partners where available. When you buy through these
links, TechCrunch may earn an affiliate commission.

Jon Evans

You may know Jon Evans as a former TechCrunch columnist or from his engineering and CTO roles, but he is also a novelist. Most of his books are technothrillers
painting travelers caught in tricky situations in exotic locations.
</item 70>

<item 71>
The best gifts to level up a home theater (Polygon, 2023-12-13T16:30:00+00:00)
Govee Envisual TV backlight kit

If you want to add drama and atmosphere to your nightly viewings, consider the Govee Envisual TV backlight kit, which uses a mountable camera to track what’s on
your screen to then project a matching light show behind the TV — almost as if the colors were bleeding off the screen.

Once you’ve got it set up by attaching the camera to either the top or bottom of your TV, you can manage the LED lights with the Govee Home app, or trigger them
via voice commands, thanks to Alexa and Google Assistant support.
</item 71>

<item 72>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 72>

<item 73>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
And it’s depressing to think that my mum is in so few of our family photos because she was always the person on the other side of the camera.

A decent Bluetooth-enabled tripod can resolve these issues. I’ve had good experiences using Atumtek’s 60-inch Self-Stick Tripod — it features a discreet,
detachable Bluetooth shutter remote that you can pair with your smartphone, sparing you from having to set a timer and run like hell. Simply get into position
and use the remote to snap as many shots as you need to ensure it’s caught you at a flattering angle. It also extends up to 60 inches to squeeze everyone into a
group selfie if you’re using it as a selfie stick. This could be a brilliant gift for any “Instagram boyfriends” who spend hours of their vacations as their
partner’s dedicated paparazzi.
</item 73>

<item 74>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Embrace the magic of Christmas

(The White Company)

From counting down the days with an Advent calendar, to making your own decorations, or simply digging out your favourite festive fashions, the season is full
of little moments that make Christmas so unique, so give yourself time to enjoy the wonder of it all.

This Snowy Advent Calendar will appeal to younger members of the family – a charming penguin with 25 numbered pockets that you’ll have fun filling with treats
and gifts. Made from super soft velboa faux fur, no-one will be able to resist giving it a cuddle when its pockets are finally empty.

You’ll also find an Advent Calendar that comes packed with daily indulgent treats in its 25 drawers. We’ve had a sneak peak and can reveal it contains candles,
shower gels, nail creams and more seasonal scents and wellness goodies – 25 moments of joy!

These days, everyone loves a Christmas jumper, but you can still keep snug with a touch of elegance while dressing for the season.
</item 74>

<item 75>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 75>

<item 76>
Govee’s 6.56-foot (2m) M1 Matter-compatible LED strip is discounted for Halloween and the holidays. It displays millions of colors and white shades, supports
music-synced effects, and works with a range of smart-home platforms via Matter. Amazon offers it for $44.99 with an on-page coupon—an all-time low and $15
off—while Govee sells it for $48 through October 31.
</item 76>

<item 77>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
You'll see less content cut off, and it isn't as narrow on your eyes. It also has great color and comes with an arm mount that makes it easy to set up.

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals

Home and Kitchen Deals

We've got the kitchen covered with our Best Blenders, Best Juicers, and Best Chef's Knives guides.

Photograph: Target

Mixers haven't changed much since they were introduced over a century ago, which is always the mark of a great tool. This 4.5-quart bowl model is slightly less
powerful than some, but it's still strong enough to knead dough, cream butter, and whip up big batches of holiday cookies.
</item 77>

<item 78>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It’s not the prettiest accessory one can attach to their desk, but it is highly functional.

Charging station

Jess Weatherbed, news writer

I got this as a birthday present from my partner after several months of arguing over our sleeping arrangements. Something about me trailing the charging cables
for my devices in the bed being “dangerous” and “extremely uncomfortable.” Anyway, after begrudgingly acknowledging my poor charging habits, I have to admit
that having this on my desk has had benefits outside of not garroting myself mid-slumber.

My iPhone, Apple Watch, and wireless earbuds rarely run out of juice, as I no longer fall asleep before plugging them in. I’ve also taken to using the charger’s
upright positioning for phones to my advantage — serving as a desk clock, a tiny display for Slack or Discord, and as a hub to remotely control the various
smart devices around my home. It helps me separate the device from being my phone and instead helps me build the habit of it being another tool to boost my
productivity.
</item 78>

<item 79>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Americans started preparing their Thanksgiving menus weeks ago, with the requisite turkeys and stuffing ingredients likely already purchased for the holiday,
which is celebrated this year on Thursday 23 November.

Apart from the food - arguably the main component of the day - the holiday is a beloved time of year when Americans come together to celebrate what they are
thankful for, either with family or friends.

In America, Thanksgiving is a cultural holiday that symbolises peace, thankfulness, and the beginning of the holiday season.

What is Thanksgiving and where did it come from?
</item 79>

<item 80>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
EXPERIENCES VS. GIFTS

Another great way to save money is to skip material gifts and instead, grant your time. In many cases, your family would rather spend quality time with you.

Alev recommended planning low-cost activities such as a hike with your family, or attending a free event in your city. Other options can be a holiday movie
marathon with your friends, a free museum with your parents or a volunteering day with your family.

USE CREDIT RESPONSIBLY

Since Plauché is already paying her student loan debt every month, she is avoiding using her credit card this holiday season to avoid carrying more debt.

If using your credit card is your only option, it’s important that you use it wisely.

If you struggle with overspending during the holidays, Alev also recommends setting a budget for each of your credit cards.
</item 80>

<item 81>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
That isn’t necessarily a cause for concern, as long as you inform your significant other about the interworkings of your family dynamics.

“I think that we tend to be our best relational self when we’ve really done the work around understanding all of our past relationships,” Zar explained. “You
can tell your partner: ‘I don’t have a close relationship with my brother, and here’s why. Here are the intentional choices that I’ve made around it.’ Or you
can say: ‘Here’s my chosen family. These are the people who are important to me.’ Your significant other will see that you’ve been introspective and have
takeaways around how you’ve navigated your family’s origin.”

As long as you and your partner have discussed your relationship expectations - both before and during the holidays – introducing them to your family may deepen
your relationship and could be a step in the right direction.
</item 81>

<item 82>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
So when fellow video extraordinaire Vjeran Pavic (The Verge’s supervising producer) recently surprised me with a very cute birthday note and this magical little
gadget, I was elated.

And if that wasn’t enough, it has a carabiner hook. It is everything I have ever wanted in a rubber case and more. To have both my SD card reader and all my
cards in one place is priceless (well, actually $39.95). Thank you, Vjeran. <3

A mobile tripod for holiday snaps

Jess Weatherbed, news writer

When you go on holiday with your partner or family, you generally get stuck with three options when it comes to taking group photographs: a cramped selfie,
leaving someone out to take the picture, or asking a total stranger to take it for you. Not to be dramatic or anything, but I’d rather not ruin my vacation by
trying to figure out which individuals nearby are the least likely to dip the minute I hand over my phone.
</item 82>

<item 83>
The 2023 WIRED, Engadget, Polygon, and Verge deal guides covered TVs, audio, phones, wearables, gaming, smart-home gear, and services, with discounts checked
against recent prices. Standouts included LG C3 and Samsung OLED TVs, Sony X90L, Sonos Arc/Beam, JBL Atmos soundbars, and Roku Streambar. Other picks ranged
from Switch OLED, Quest 2, Pixel devices, and Apple Watch to smart displays, thermostats
</item 83>

<item 84>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $8.95+ Amazon Mark-My-Time

Echo Dot Kids (fifth-gen) The animal-themed kids version of Amazon’s latest Echo Dot boasts all the same features as the regular model but comes equipped with a
selection of age-appropriate games. The Alexa speaker also comes with a one-year subscription to Amazon Kids Plus (which houses a large assortment of
audiobooks) and a two-year accident protection plan.

Price: $27.99 Amazon Best Buy Target

Shadows in the Forest Shadows in the Forest is a cute tabletop game you can play in the dark, a la flashlight tag. Anywhere from two to seven players can join
in on this asymmetrical game, which is easy enough to play for the whole family. One player uses the lantern to search for the other players’ Shadowling
characters, encouraging the group to work together.

Price: $31.99 Amazon Legacy Toys

A Very Spidey Christmas Remember that brief gag from Spider-Man: Into the Spider-Verse about Spider-Man having a Christmas album? No?
</item 84>

<item 85>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“I think anytime that emotions are heightened, with the holidays certainly being one of those times, our expectations are really high,” she said. “We’re
expecting it to be this joyful, happy, perfect occasion. So, we sometimes forget that the holidays come with a lot of stress.”

Despite tensions between relatives at the dinner table, that doesn’t mean your relationship shouldn’t be celebrated. Saba Lurie is a licensed marriage and
family therapist at Take Root Thereapy in California. She explained to The Independent that while there isn’t a right or wrong time to introduce your partner to
your family, the intentions of such an introduction must be clear. Not only should you have already discussed where your relationship is headed, but you should
also tell your partner everything they need to know about your family.

“I think you should tell the person why you’re bringing them home for the holidays, so you’re on the same page about the intentions and what’s motivating the
decision to include,” she said.
</item 85>

<item 86>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Black Friday and Cyber Monday may be in the past, but some sales are still hanging around (although maybe not for long). For more leftover deals we recommend
across all categories, be sure to check out the rest of the Cyber Monday still available here.

Every month or so, we like to ask our staff about their favorite stuff — whether it’s pet toys, travel aids, kitchen gadgets, or straightforward tech. And the
results are usually very different, very interesting, and a lot of fun.

In celebration of the annual post-Thanksgiving sales, we looked through some of our recent “favorites” articles and found deals on a lot of the tech, kitchen
tools, travel aids, and pet toys we like. We thought we’d list a few in case you’ve read about them in the past and thought, “Well, that sort of sounds good,
but it’s a bit pricey.”
</item 86>

<item 87>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
However, if you want to keep track of all the ghosties and ghoulies that’ll soon pay your front door a visit on Halloween, you can pick up the Blink Video
Doorbell with the latest Blink Outdoor security camera on Amazon for just $89.99 ($90 off).

Both of the 1080p cameras come with tech that’ll allow you to clearly see trick-or-treaters even after the sun goes down, in addition to support for motion
detection and two-way audio. The battery-powered Blink Outdoor 4 also covers a wider field of view and supports person detection, which wasn’t the case with the
prior model.

As budget picks, they lack some premium features, including smart alerts. You’ll also have to pay extra for features like cloud-based storage, though,
otherwise, they’re a pair of great security devices that’ll protect your home just fine for years to come.
</item 87>

<item 88>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
27, includes both a ton of deals carried over from Black Friday plus some new ones.

We're curating a running list of Amazon's best Cyber Weekend deals, spotlighting some of our favorites and noting when good deals inevitably sell out. Read on
for the full rundown, and check back often: We're going to be updating this story incessantly as the sale continues, as well as our even bigger (if you can
imagine) list of Cyber Monday deals across more retailers.

Note: All newly added deals are marked with a ✨, while deals with a 🔥 have dropped to an all-time low price. Amazon's invite-only deals for Prime members are
marked with a 📨. Deals with a strikeout were either sold out or expired at the time of writing.

Echo, Fire TV, and Kindle deals

Why we like it

An Echo Show is a subtle yet game-changing addition to any room — and for less than $40 with this rollover Black Friday to Cyber Monday deal, there's little
reason to not make your life easier.
</item 88>

<item 89>
Polygon’s coverage ranges from celebrity stories—including *The Crown*, Britney Spears, Taylor Swift, and the Sphere—to standout 2023 games such as *Hi-Fi
Rush*, *Dredge*, and *Tears of the Kingdom*. It also explores Danny Elfman’s performances, Halloween and horror recommendations, classic and modern noir, and
year-end film picks spanning horror, drama, animation, comedy, and fantasy, alongside TV recommendations.
</item 89>

<item 90>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
In the consumer electronics space, we expect most companies to have some sort of Black Friday promotion, so that means you will likely be able to get big-ticket
items from brands like Apple, Samsung, Google, Sony, LG, Sonos and others for much cheaper prices.

Your Black Friday Shopping Guide: See all of Yahoo’s Black Friday coverage, here. Follow Engadget for Black Friday tech deals. Learn about Black Friday trends
on In The Know. Hear from Autoblog’s experts on the best Black Friday deals for your car, garage, and home, and find Black Friday sales to shop on AOL,
handpicked just for you.
</item 90>

<item 91>
Engadget’s October 10, 2023 Prime Day headphones guide links readers to its broader deal coverage and shopping recommendations from Yahoo Life, In The Know,
Autoblog, and AOL. The excerpt provides no specific headphone deals or prices.
</item 91>

<item 92>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Nevertheless, if you’re comfortable with these omissions, the first-gen model is still a good wearable to buy at this price.

Google Pixel Watch $ 200 $ 350 43 % off $ 200 $ 200 $ 350 43 % off Google’s first in-house smartwatch has a beautiful domed display and native Fitbit
integration for health tracking. The 41mm wearable comes with six months of Fitbit Premium and three months of YouTube Music. Verge readers can buy the wearable
at Wellbots for $199.99 when they use coupon code VERGEPIX80 at checkout. $200 at Wellbots

In case you missed it, you can still buy a couple of Blink security cameras and video doorbells for about half the price, which translates to some pretty good
deals on Blink Mini cameras and other gadgets.
</item 92>

<item 93>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
And while I’ve long been a proponent of MPOWERD’s solar-powered Luci lanterns, I recently picked up the company’s like-minded string lights for car camping and
overnight jaunts in the backcountry when I don’t mind toting a little extra weight with me.

The 18-foot string is certainly not the brightest you can buy — it packs a series of 100-lumen LEDs, whereas your average headlamp might offer 400 — but it can
swap between six different colors and features a 2,000mAh battery for when your phone needs some emergency juice. Best of all, you can charge the lights via USB
or solar, meaning you can spend less time worrying about how to keep them going and more time taking in the vibes.

Memory card holder and reader

Becca Farsace, senior producer

As a video person who is constantly on the move, there is nothing better than the consolidation of gear — especially when it pertains to dongles.
</item 93>

<item 94>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Halloween isn’t the only holiday on the horizon now that October is drawing to a close. Once the clock strikes midnight on October 31st, Mariah Carey will
defrost, peppermint mochas will inevitably return, and the 2023 holiday season will have officially begun.

Thankfully for those looking to get in the festive spirit, Govee’s Matter-ready LED Strip Light M1 is on sale for an all-time low of $44.99 ($15 off) at Amazon
when you clip the on-page coupon. You can also buy it for $3 more direct from Govee through October 31st, which is still one of its better prices to date.

While handy throughout the year, Govee’s 6.56-foot (2m) light strip is particularly convenient during Halloween and other holidays. Not only can the bright,
tunable LEDs flash and blink to the beat of your music, but they can also act as a festive piece of decor that adds a pop of color to your holiday parties.
</item 94>

<item 95>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Love Letter is on sale at Amazon for $6.29 (around $9 off). The fairly simple card game for two to six players is easy to get into and acts as a great intro to
more elaborate tabletop games.

Govee 100ft Smart LED Strip Lights $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Govee’s basic 100ft LED smart light strip comes with 64 preset scenes so you can
create different vibes based on your emotions, holidays, nature, and more. It also offers various music modes and connects to your phone via Bluetooth or the
Govee Home app. $15 at Amazon

Tekton Everybit Tech Rescue Kit $ 22 $ 29 24 % off $ 22 $ 22 $ 29 24 % off A 46-piece screwdriver kit that can help you repair practically any tech device out
there.
</item 95>

<item 96>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

As Thanksgiving fast approaches, Americans are in the midst of writing their menus and buying the ingredients for their lavish feasts. And although it’s a day
filled with food and family, there is another popular tradition that’s held around the holiday: Friendsgiving.

Every year, Thanksgiving is celebrated on the fourth Thursday of the month, with the holiday falling on 23 November this year.
</item 96>

<item 97>
Holiday introductions can deepen intimacy, but there’s no universally right time; decide based on your relationship and family dynamics. With 41% of US adults
reporting increased holiday stress, experts advise discussing your relationship’s intentions, briefing your partner on family tensions and relatives on anything
potentially surprising, and agreeing on boundaries and logistics (such as sleeping arrangements). Avoid oversharing beforehand, check in with your partner
during visits, and make time together to reset.
</item 97>

<item 98>
2023 WIRED, Engadget, Polygon and Verge guides tracked Prime Day, Black Friday and Cyber Monday deals across tech, gaming, home and gifts, with price checks,
shipping deadlines and price matching. Sony headphones stood out: XM5 at record-low $328, XM4 at $248; AirPods Pro cost $169–189. Other picks included OLED TVs,
Sonos, Switch OLED, Quest 2, Apple and Samsung devices, and gaming controllers. Walmart promoted 180
</item 98>

<item 99>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
Hi, friends! Welcome to Installer No. 14, your guide to the best and Verge-iest stuff in the world. (If you’re new here, welcome, you’re my favorite, so happy
you’re here, and also, you can read all the old editions at the Installer homepage.)

I also have for you a rundown of the best tools for managing money, new gadgets from Valve and Humane, way too many writing apps, new stuff from ChatGPT, and
much more.

As always, the best part of Installer is your ideas and tips. What are you into right now? What have you been reading / watching / learning / doing that
everyone should know about? Tell me everything: installer@theverge.com. And if you know someone else who might enjoy Installer, forward it to them and tell them
to subscribe here.

Big week in the Installerverse! Let’s get to it.
</item 99>

<item 100>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
For those into buying books from local bookstores, there’s also a gift card for Bookshop.org .

(Barnes & Noble, Amazon, or Best Buy) might be a good idea. For those into buying books from local bookstores, there’s also a gift card for . For those who
prefer traditional newspapers and magazines, you can gift a subscription to The New York Times or The Washington Post, or publications catered to specific
interests like Cosmopolitan and National Geographic.

Gifts for the creatives

Movie buffs and bibliophiles are easy to shop for, but what do you get the creative type? It’s actually not that hard — just buy them something to help them
create, whether that’s an online course or access to a new tool. Below are a few subscriptions and gift cards creators will love that you can also buy last
minute.

A MasterClass membership (which starts at $10 a month) provides access to classes taught by world leaders and other subject matter experts, including
screenwriters, musicians, and business experts.
</item 100>
=== END ITEM id=e9ba4837fff3e29b ===
