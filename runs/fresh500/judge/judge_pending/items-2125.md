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

=== ITEM id=603920f3649eb354 ===
Gold sentences and facts:
Sentence 0: During Prime Day this past summer, Amazon introduced invite-only deals—a system to help make it easier for Prime members to access deals that are expected to sell out quickly—and the company brought it back for Prime Big Deal Days.
  Fact 0.0: Amazon introduced invite-only deals during Prime Day this past summer.
  Fact 0.1: The invite-only deals are a system to help Prime members access deals that are expected to sell out quickly.
  Fact 0.2: The invite-only deals system makes it easier for Prime members to access deals expected to sell out quickly.
  Fact 0.3: Amazon brought the invite-only deals back for Prime Big Deal Days.
Sentence 1: You can get this two-pack at Amazon for $15.99, so you can keep one at home and then put the other in a bag you bring around during everyday travels.
  Fact 1.0: A two-pack is available at Amazon for $15.99.
  Fact 1.1: The two-pack can be kept one at home and the other in a bag brought around during everyday travels.
Sentence 2: “Selling on Amazon is a life-changing opportunity and the amount of sellers that throw stones at the platform is astounding,” one user wrote.
  Fact 2.0: One user wrote that selling on Amazon is a life-changing opportunity.
  Fact 2.1: One user wrote that the amount of sellers that throw stones at the platform is astounding.

Retrieved items:
<item 1>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can also use it to power up
smartphones, tablets, and other gadgets.

for $7.99 ($12 off) at Amazon. The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can
also use it to power up smartphones, tablets, and other gadgets. PopSockets is taking 25 percent off various grips, mounts, cases, and other accessories,
including this PopGrip for MagSafe phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer.

phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer. The worst thing about AirTags is you need something to stick them
in. Here’s a pack of four AirTag keychain holders for $8.91.
</item 1>

<item 2>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It performs best in a PC with a PCIe 4.0 motherboard or in a PS5 (with a requisite heatsink). $70 at Amazon (1TB, with heatsink)

The Western Digital WD_Black C50 Storage Expansion Card for Xbox Series X / S consoles is selling for a new low price of $124.99 ($25 off) at Amazon.

Tabletop games

Catan $ 27 $ 49 45 % off $ 27 $ 27 $ 49 45 % off The iconic board game classic that has players strategically competing and trading for resources. $27 at
Amazon$29 at Target

Happy Salmon is selling for just $8.63 ($4 off) at Amazon. The kid-friendly party card game by the Exploding Kittens creators is something you can play to
completion in just a few minutes. It’s a great ice breaker for adults and children alike, getting everyone out of their seats and quickly causing a raucous.
</item 2>

<item 3>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Although it's pricey, this is an excellent monitor for those who want a really accurate and sharp screen. Equipped with a 12-megapixel camera, along with
built-in mics and speakers, it's ideal for video calls too. This is also the lowest price we've tracked, yet.

Photograph: Amazon

One of our top picks from our building your own PC guide, AMD's 16-core behemoth is a killer CPU for high-end 4K or 144-Hz gaming. It has some special
requirements. It gets so hot there's no way you should put it into a PC without a liquid cooler like the Asus ROG Ryujin II Liquid Cooler.

Plugable's USB-C Triple Display Docking Station is a great choice, especially for anyone using more than one monitor. It supports up to three displays at once
(either HDMI or DisplayPort for each). The dock also packs six USB 3.0 ports (two on the front, four in the back) and a gigabit Ethernet port.
</item 3>

<item 4>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
Discounts on Apple products are few and far between. Luckily, with Amazon's second big sale event of the year (officially called Prime Big Deal Days), we've
found a variety of Prime Day Apple deals. That includes iPads, Apple Watches, iPhone cases, and MagSafe accessories. These deals aren't just at Amazon
either—we've linked to other retailers like Best Buy when available.

WIRED Featured Deals

Updated October 11: We added new deals on the Apple Magic Keyboard, Apple Studio Display, ESR HaloLock 3-in-1 Travel Wireless Charging Set, Monoprice Extra Wide
Microfiber Desk Mat, and Apple AirTags.

Table of Contents

We test products year-round and independently recommend the best. If you buy something using links in our stories, we may earn a commission. This helps support
our journalism. Learn more.

iPad Deals

If you'd like more info, check out our Best iPads guide for an overview of every iPad model.
</item 4>

<item 5>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
If you have an iPhone 14 or earlier, you can never own too many Lightning cables. These cables from Nomad are durable, come with the choice between USB-C and
USB-A for the other end, and are available in different lengths.

We're fans of Incipio cases—we've included them in our Best iPhones 15 Cases and Best Samsung Galaxy S23 Cases guides. For Cyber Monday, the company is offering
up to 50 percent off a wide selection of cases and accessories.

Photograph: Zugu

We named this the best iPad folio case we've ever tested. Why? It's durable, with a lip around the edges of the screen that protects the expensive glass if
dropped, and the buttons feel solid, yet easy to use. The magnetized cover stays securely shut, and it can be reversed to become a stand in eight different
angles. Don't have a 2022 10.9-inch iPad? No problem.
</item 5>

<item 6>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
The performance is fast, the recharging is fast. It even looks fast. It has a bright, 120-Hz AMOLED screen, great speakers, and surprisingly good battery life
for all that. Our main gripe is the IP64 water- and dust-resistance rating, which is not nearly as good as other flagship phones.

Ugreen's charger is, as the name suggests, a 145-watt charger with a 25,000-mAh battery. It's surprisingly compact for the power it provides, although at 1.1
pounds, it's definitely not ultralight. There are two USB-C ports and one USB-A port. What sets the Ugreen apart is that you can actually draw 145 watts while
charging. That works out to one USB-C port at 100W and the other at 45W. Very few other batteries we've tested are capable of that feat.

Photograph: Anker

The Anker Nano is one of our favorite portable power banks, particularly for phones.
</item 6>

<item 7>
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
</item 7>

<item 8>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$16 at Amazon

Dbrand leather phone skins $ 24 $ 35 31 % off $ 24 $ 24 $ 35 31 % off Dbrand’s leather skins add a little grip to the back of a slick phone, but they’re mostly
a style choice. They’re high quality and non-damaging. $24 at Dbrand

EWA’s MagOne magnetic phone grip is on sale for $15.99 ($4 off) at Amazon. It’s a grip and kickstand in one, making bigger phones a little more wieldy without
getting in the way of MagSafe charging.

is on sale for $15.99 ($4 off) at Amazon. It’s a grip and kickstand in one, making bigger phones a little more wieldy without getting in the way of MagSafe
charging. You can buy Uni’s 10-foot USB-C to USB-C cable for $7.99 ($12 off) at Amazon.
</item 8>

<item 9>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
We believe the mid-tier plan, Surfshark One, will be the best for most people and a two-year plan is down to $2.69 per month, with an additional four months of
services thrown in for free.

Samsung M80C Smart Monitor

Samsung’s Smart Monitor M80C is $300 off and down to $400 right now. The selling point for this display, and really any Samsung Smart Monitor, is that it pulls
triple duty as an external display, a smart TV and an IoT hub. In addition to connecting it to your computer, you can use it standalone as a TV thanks to the
built-in TV operating system and included remote, and the embedded SmartThings hub lets you directly connect things like smart lights and other gear to the
display.

Motorola razr+

The Moto razr+ is 30 percent off and down to a record low of $700.
</item 9>

<item 10>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
If you want to stay powered up on your travels, you need a travel adapter, and this one from Epicka is the budget pick in our Best Travel Adapters guide. It
works in more than 150 countries and has four USB-A ports on the bottom, plus a 15-watt USB-C port on the side. It has dropped this low before, but not for a
while.

Get not one, not two, but four of our favorite smart bulbs for the best price we've seen all year. These smart bulbs are easy to use, beautifully vibrant, comes
with a variety of present colors, and work with Amazon Alexa and Google Assistant.

Photograph: Nanoleaf

We love this light kit for adding fun ambient lighting to any room. Each hexagon is its own light, so you can control and customize the hexagons into just about
any design of your choosing—both in color schemes. and onto your wall. Just grab a level to make sure you put them on straight!
</item 10>

<item 11>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
There's even a built-in display to monitor stats like temperature and remaining battery percentage.

This heavy metal brick is a good option for charging laptops and smaller gadgets. It packs 20,000 mAh and supports a wide variety of fast charging standards.
There is one USB-C PD port rated at 65 watts, two USB-A QC ports at 30 watts apiece, and a micro-USB input (though you are best using the USB-C to recharge it).
We haven't seen it go on sale very often.

This travel kit from ESR works well if you want something that can prop your iPhone in portrait or landscape orientation. It can also display your Apple Watch
in Nightstand mode, so you can peek and see how long before you must get out of bed. The main body folds open with a MagSafe charging pad for your iPhone and a
slot behind for your AirPods. We have seen this dip a little lower, but this is still a solid deal.
</item 11>

<item 12>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
OtterBox Fast Charge Power Bank

OtterBox Fast Charge Power Bank 15,000 mAh $36 $45 Save $9 See at Amazon

The OtterBox Fast Charge Power Bank is currently just $36 for the 15,000mAh capacity model, which is the version we tested and recommend in our portable battery
guide. This pack looks sharp and delivers a fast and reliable charge via USB-C or USB-A.

SanDisk 128GB microSDXC Card for Nintendo Switch

SanDisk 128GB microSDXC-Card Licensed for Nintendo-Switch $18 $31 Save $13 See at Amazon

If you need more room on your Switch, SanDisk's officially licensed microSDXC card is a good pick, particularly when it’s on sale. Right now a 128GB model is
within a dollar of its all-time low at just $18.
</item 12>

<item 13>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It clicks right into the bottom of your device, and even comes in fun colors. This model has a 12-watt Lightning connector but there is a 22.5-watt USB-C
version for the iPhone 15 or Android phones for $22 ($10 off). Both connectors fold away when you aren't using them. If you use a particularly thick case, this
may not work. You'll likely be able to charge most phones fully once before needing to recharge the power bank itself via the included USB-C cable.

We are big fans of the Backbone One (8/10, WIRED recommends) and it appears in our Best Mobile Game Controllers guide. It slides open to cradle your phone and
is very responsive, with buttons and bumpers that feel nice and clicky. The USB-C version that is on sale will work with most Android phones and the new iPhone
15 range.

This 2-in-1 charger is featured in our guide to the Best MagSafe Accessories. The price matches the lowest we have tracked.
</item 13>

<item 14>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon-branded products range from home essentials like paper towels and batteries to snacks, office supplies, over-the-counter medicines, and more. This deal
is an easy way to stock up on frequently-used items for cheap.

Gift card deals are only worthwhile if you'd be spending the money anyway. With brands like Doordash, Instacart, Fandango, and more featured in this sale,
chances are you can find a worthy discount. Each card has a unique coupon code listed on the product page. Enter it during checkout to save.

Photograph: Amazon

Amazon devices are almost always going on sale, but this is an especially nice deal since it comes with a free smart plug that typically sells for about $20. It
isn't the same exact model, but a similar Kasa plug is the top pick in our Best Smart Plugs guide. The Echo Dot (5th Gen) is one of our favorite Alexa speakers.
You can use the included smart plug to do things like ask Alexa to turn off your box fan or turn on a lamp.
</item 14>

<item 15>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 15>

<item 16>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
You can use it to charge your iPhone (at the fastest 15-watt charging speed Apple allows), fast-charge the Apple Watch Series 7/8/9/Ultra, and use the base to
power up your AirPods Pro (or AirPods with a wireless charging case) simultaneously all from a single outlet. It dipped as low as $100 back in August, but this
is still a great deal.

We like Anker's chargers and its Prime range employs GaN technology to shrink the size down. This 67-watt charger has fold-out prongs and offers two USB-C ports
and one USB-A. It supports fast charging for iPhones (in addition to Pixel phones and Samsung Galaxy phones) but can also charge a MacBook.

Photograph: Satechi

This handy charger has enough power to juice up two MacBook Pro models simultaneously. But it's also great if you have a lot of devices around your desk that
constantly need to be charged.
</item 16>

<item 17>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It charges at the maximum 15-watt rate, and you can turn your iPhone sideways for iOS 17’s new StandBy mode, converting it into a bedside alarm clock.

Anker 737 Power Bank Photograph: Anker

We just added this power bank as our top upgrade pick in our guide to the Best Portable Chargers. It's pricey, but today's deal makes it more accessible. It
charges from zero to completely full in an hour and boasts a whopping 24,000-mAh capacity. And it's powerful enough to charge laptops and tablets as well as
phones and other gadgets. There's even a built-in display to monitor stats like temperature and remaining battery percentage.

Nomad's wireless charger is one of our favorite MagSafe wireless chargers. It delivers the maximum 15-watt charging speed possible, but it's not meant to be
held up while you use the phone. It doesn't have a power adapter but includes a USB-C-to-USB-C cable. It'll sit securely on your desk and can charge an Apple
Watch, too.
</item 17>

<item 18>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon Prime Day Part II is here, and that means a fresh batch of Prime Day deals. Technically Amazon calls this Prime Big Deal Days, but like most people, we
think of it as Prime Day Deux. As usual, most of these Prime Day deals require a Prime membership, but you can snag a 30-day free trial to make the most of the
event. We've been combing Amazon's website to bring you the best discounts on laptops, tablets, kitchen and home gear, headphones, and plenty more.

We test products year-round and handpicked these deals. Products that are sold out or no longer discounted as of publishing will be crossed out. We'll update
this guide regularly throughout Prime Day by adding fresh deals and removing dead deals.

WIRED Featured Deals

Table of Contents

If you buy something using links in our stories, we may earn a commission. This helps support our journalism. Learn more.

Best Prime Day Amazon Device Deals

The discount will apply automatically during checkout once you meet the $40 order threshold on select products.
</item 18>

<item 19>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It's not a huge discount, but this is the lowest price we've seen.

This charger packs two USB-C ports, one of which can output 65 watts when used alone. If you plug two devices in, the top will deliver 45 watts and the bottom
can do 20 watts. It also folds up and looks super sleek.

Satechi Duo Wireless Charger Stand and Power Bank Photograph: Satechi

Click the coupon button to see the full discount at checkout. The Satechi Duo combines the convenience of wireless charging with the portability of a power
bank. It has a 10,000-mAh capacity (complete with LEDs to show you how much juice you have left) and can wirelessly charge both your phone and a wireless
earbuds case (as long as it's Qi-certified). There's also a USB-C port to power up a third device.
</item 19>

<item 20>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$400 at Amazon (refurbished)

Jsaux Mod Case for Steam Deck $ 24 $ 30 20 % off $ 24 $ 24 $ 30 20 % off A protective modular case system for Valve’s Steam Deck. It consists of a base case
with grippy texture, a built-in kickstand, a removable lid, and a rear mounting system that can attach a power bank using an adjustable strap or Jsaux’s add-on
cooling fan. $24 at Amazon

Jsaux’s 45W USB-C charger with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a
Nintendo Switch or just about any USB-C phone or tablet. It’s just $15.19 ($3 off) right now at Amazon.

with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a Nintendo Switch or just about
any USB-C phone or tablet.
</item 20>

<item 21>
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
</item 21>

<item 22>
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
</item 22>

<item 23>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It fluctuates in price very often, but it's still a good deal.

Satechi's fold-up wireless charging stand has a 10,000-mAh capacity (complete with LEDs to show you how much juice you have left) and can wirelessly charge both
your phone and a wireless earbuds case (as long as it's Qi-certified). There's also a USB-C port to power up a third device. The only gripe we have is that it's
slow—delivering 10 watts of wireless charging power for phones (7.5 watts for iPhones), 5 watts for earbuds, and 10 watts via the USB-C port.

Apple 35-Watt Dual USB-C Port Compact Power Adapter Photograph: Apple

Apple's dual USB-C port power adapter is an essential accessory if you have a tendency to forget to pack chargers for your devices on the go. With two USB-C
ports, you can use it to recharge both your iPhone and MacBook simultaneously.
</item 23>

<item 24>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Backbone says the USB-C models will work with Apple’s new iPhone 15 lineup as well.

Crucial MX500

The Crucial MX500 internal drive is on sale for $46 right now. It's been an Engadget favorite for a while thanks to its sequential read speeds of 560MB/s and a
standard 2.5-inch design that should make it easy to swap in for your desktop's or laptop's used-up drive.

Your October Prime Day Shopping Guide: See all of our Prime Day coverage. Shop the best Prime Day deals on Yahoo Life. Follow Engadget for Prime Day tech deals.
Learn about Prime Day trends on In The Know. Hear from Autoblog’s experts on the best Fall Prime Day deals for your car, garage, and home, and find Prime Day
sales to shop on AOL, handpicked just for you.
</item 24>

<item 25>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This price matches the lowest we have seen.

Turn anything plugged into an outlet into a smart device with a smart plug. Our favorite mini smart plug from Kasa is on sale—usually available for around $17,
snagging these great plugs for $6 each is a steal. It's easy to control and create routines, and these bulbs work with Google Assistant, Amazon Alexa, and
Samsung SmartThings.

Philips Hue White and Color Ambiance Starter Kit Photograph: Amazon

Philips Hue's smart bulb starter kit isn't a cheap investment, and we usually only recommend it if you're looking for an upgraded kit. But it is a little
cheaper right now to get three bulbs, a smart switch, and Philips' smart home hub, which you can use with older Philips bulbs and other third-party accessories.
It's the lowest deal we've seen on this kit in months.

The Netgear Nighthawk series of routers are well regarded and make up some of the picks in our Best Routers guide.
</item 25>

<item 26>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
One of the company's 67W USB-C chargers is 37 percent off, bringing it to $38 and matching its all-time low. Our top 65W fast wall charger, Anker's 735
GaNPrime, is down to a new low price after a 38 percent discount. And the Anker Nano Power Bank is seeing one of its first discounts since coming on the market
a couple months ago.

Meta Quest 2 VR headset

The Meta Quest 2 VR headset is $50 off and down to $249 at several retailers. That matches the best price we’ve seen. At GameStop and Target, you can get the
device with a $50 gift card. Despite the launch of the impressive Quest 3, we still consider the Quest 2 to be one of the best VR headsets available right now —
precisely because of its more affordable price.
</item 26>

<item 27>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Older buildings especially suffer from what I can only describe as loose socket syndrome, where those very convenient modern boxy socket extenders with five
different USB and USB-C charging ports simply cannot stay in place and fall right out of the wall because they’re too heavy. After one (totally pleasant)
vacation where I had to charge my phone, watch, AirPods, and laptop in a weird corner of my room with the plug-in charging hub propped up on a strategically
balanced mountain of books and sham pillows, I bought this Anker combination extension cord / power strip. It’s not a full power strip — just a cube with a few
sockets along with USB and USB-C charging ports at the end of a five-foot cable. I’ve brought it on a few trips since then. It takes up extra space in my
suitcase but each time has left me feeling vindicated about the purchase.

The three prongs at the end of the cable are static, rather than folding flat for easy packing.
</item 27>

<item 28>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Read our review.

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

The best video doorbell deals

Blink’s Video Doorbell is half off at Best Buy right now, where you can grab it for just $29.99. The budget-friendly doorbell only features 1080p video, but it
offers all the basics, including motion-activated recording and alerts, night vision, and two-way audio.

The best smart security camera deals

Ring Floodlight Cam Wired Pro $ 200 $ 250 20 % off $ 200 $ 200 $ 250 20 % off The Ring Floodlight Cam Wired Pro delivers high-quality video with adjustable,
accurate motion detection, 2,000 lumens of light, and a good digital zoom. It offers smart alerts for people or motion and works with Ring or Alexa apps but not
any other smart home platform.
</item 28>

<item 29>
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
</item 29>

<item 30>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Retailer memberships will pay for themselves (eventually)

To get early access to Black Friday and Cyber Monday deals — or to get access at all — some retailers offer memberships. Most are familiar with Amazon Prime,
which offers a free 30-day trial and unlocks special prices on top of free shipping and other perks, but there are others. Costco is another popular example
that’s been around for a while. Its $60 membership pays for itself quickly with holiday purchases, especially if you buy food products in bulk (this is outside
of Polygon’s purview, but you cannot beat its deal on Kerrygold butter).

Walmart Plus costs $99 per year ($50 for a limited time), and serves as a ticket to get in on deals before other Walmart shoppers, plus other perks. Note: You
won’t get early access to deals with its free 30-day trial; you must be a paid member to earn access, so hit “Skip trial for Early Access” when signing up.
</item 30>

<item 31>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
You can just take it off to wirelessly charge your device.

This cable can do it all, which is why it's currently sitting at the top of our Best USB-C Cables guide. It can deliver 100 watts, transfer data at up to 40
Gbps, and serve an 8K display (or two 4K displays). It supports DisplayPort Alt Mode (DP Alt Mode), USB Power Delivery (USB-PD), and PPS, and it is
backward-compatible with all earlier standards. It's pricey, even with the discount, but it rarely dips this low. This is also the longest size; the shorter one
is also on sale.

The Creator Kit acts as the link between your phone and various mounting solutions. It comes with a magnetic locking mount that works with the Peak Design
SlimLink phone case and a few different mounting options including a Peak Design Arca quick-release plate, a GoPro mount adapter, and a 1/4-inch tripod mount.
</item 31>

<item 32>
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
</item 32>

<item 33>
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
</item 33>

<item 34>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It has a little stand to prop it up, a short cord that goes out to an outlet, and four USB-C ports that output 100 watts each. This is the lowest price we've
tracked.

Click the coupon button to see the discount at checkout. We recommend this Baseus charger if you're looking for a high-capacity option. With a 10,000-mAh
capacity, WIRED contributor Simon Hill says it charged his iPhone 14 Pro once and then delivered an additional 64 percent the second time before tapping out. It
comes with a USB-C cable too. The 6,000-mAh version is also on sale for $30 ($20 off). These deals are only applicable to Amazon Prime members.

Apple 35-Watt Dual USB-C Port Power Adapter Photograph: Apple

If you tend to forget to pack chargers for your devices, Apple's dual USB-C port power adapter is an essential accessory.
</item 34>

<item 35>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
What Are Invite-Only Deals?

During Prime Day this past summer, Amazon introduced invite-only deals—a system to help make it easier for Prime members to access deals that are expected to
sell out quickly—and the company brought it back for Prime Big Deal Days. The feature is only available on select products but it has spread across a variety of
categories and price points.

If a specific product is part of the Invite-Only Deals system, you'll see a “Request Invite” button on the right-hand side. All you have to do is click it for a
chance to buy the product at that sale price. However, it's important to note that there's no guarantee you'll receive the invite. You can learn more about the
program and how it works in our story on How to Shop Like a Pro During Amazon Prime Day.

When is Prime Day (Prime Big Deal Days)?

The second and presumably final Amazon Prime Day 2023 is happening right about.... now. Prime Day deals started flowing at 3 am EST on October 10 and will
continue through October 11.
</item 35>

<item 36>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
Aesthetics aside, it's also a fairly well-rounded case. The cutouts are all accurate, the buttons are great, and it comes with MagSafe support. We tested this
case with the iPhone 14, but this one is for the iPhone 15 Pro Max.

Photograph: Apple

Apple AirTags are our favorite Bluetooth trackers for iPhone users. This isn't a crazy sale, but getting these in a bundle of four means you can keep track of
every set of keys, your luggage for a trip, or even your kids' backpack all at once.

Those with an iPhone 14 or earlier can never have too many Lightning cables. These cables from Nomad are durable, available in different lengths, and come with
the choice between USB-C and USB-A for the other end.

Retailer Sale Pages
</item 36>

<item 37>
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
</item 37>

<item 38>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
We highlight the LinkBuds S as an honorable mention in our wireless earbuds guide, as we like its compact design, decent noise cancellation, handy bonus
features and warm sound. It can’t match the ANC strength or battery life of the WF-1000XM5, but it also costs a fair bit less, which helps.

Apple Prime Day headphone deals

AirPods Pro

Apple AirPods Pro (USB-C) $189 $239 Save $50 See at Amazon

The USB-C version of Apple’s AirPods Pro is down to $189, which is $60 off Apple’s list price and a new low. The Lightning version is available for the same
price. This is the “best for iOS” pick in our buying guide. Both models still deliver strong ANC, a superb transparency mode and a pleasingly warm sound. They
also come with a variety of Apple-specific features, including hands-free Siri access, Find My tracking and fast pairing with other Apple devices.
</item 38>

<item 39>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Ultimately, whether it's worth getting a Nest Hub or Echo Show depends on what services you use: If you own a bunch of Nest devices and depend on apps like
Gmail, Google Calendar and Google Photos, Google's display will make sense. If you want a larger model with a webcam and stronger speakers, the 10-inch Nest Hub
Max is also on sale for $129.

Samsung T9 SSD

The latest Samsung T9 portable SSD is on sale for $110 right now for a 1TB drive, which is the best price it’s been since it came out last month. You can snag
this Black Friday deal from Amazon or Samsung directly. The T9 is the newest iteration of Samsung’s popular portable drive that we’ve long been fans of, and it
supports read and write speeds of up to 2,000 MB/s. It also has dynamic thermal guard to prevent overheating, plus it comes with a USB-C to C and USB-C to A
cords so you can use it with a variety of devices.
</item 39>

<item 40>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This 2.5-inch cube from Anker is a great compact charger. It comes with a MagSafe pad on top (that charges at up to 15 watts), a top section that hinges to a
60-degree angle to reveal a charging surface for your AirPods, and a shelf on the side that has a built-in Apple Watch charger (which can comfortably
accommodate any Apple Watch including the Ultra). You'll also get a 5-foot cable and a 30-watt charger in the box. It supports fast charging too.

Anker 737 Power Bank Photograph: Anker

We just added this power bank as our top upgrade pick in our guide to the Best Portable Chargers. It's pricey, but today's deal makes it more accessible. It
charges from zero to completely full in an hour and boasts a whopping 24,000-mAh capacity. And it's powerful enough to charge laptops and tablets as well as
phones and other gadgets. There's even a built-in display to monitor stats like temperature and remaining battery percentage.
</item 40>

<item 41>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Sony's A7 III has been superseded by the A7 IV, but it's still a very nice camera. The 24.2-megapixel sensor has fantastic dynamic range and the decently fast
phase-detection autofocus means you won't miss those key shots.

Photograph: Lexar

I swear by these cards. I have been using them for seven years now without issue (back then they were much more expensive). They're fast enough for every camera
that I've ever tested for WIRED, and I've never had any issue with them after years of life being tossed around in various camera bags.

I remain puzzled as to why CFexpress cards are so dang expensive, but they are and if your camera uses them (and most modern, high-end video cameras do) this is
about as good of a deal as we've ever seen.

SanDisk 2-TB Extreme Portable SSD Photograph: Amazon

Our favorite speedy portable SSD, the SanDisk is lightweight, with IP22-rated enclosures so it'll stand up to life on the go.
</item 41>

<item 42>
Amazon sellers sound off on the FTC's 'long-overdue' antitrust case (Cnbc | World Business News Leader, 2023-10-06T21:31:00+00:00)
“Below is a list of product(s) in your catalog that are not currently eligible to be the Featured Offer because they are not priced competitively compared to
prices for those products from retailers outside Amazon,” according to the email, which was viewed by CNBC. Unbeknownst to him, Chewy was running a discount
promotion, and dropped the price of his product by a few dollars to $39.99 – less than the $43 offer on Amazon. The algorithm had flagged it as a lower offer,
even though the item on Chewy cost $48.54 after shipping and taxes. Ruckel had to make a choice: Lower the price on Amazon or ask Chewy to raise the price of
his product. He opted for the latter.

Fred Ruckel's company Snuggly Cat makes Ripple Rug, an interactive play mat for cats.
</item 42>

<item 43>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
With two USB-C ports, you can use it to recharge both your MacBook and iPhone simultaneously. Rated at 35 watts, it's also powerful enough to recharge an iPhone
15 Pro Max or iPad Pro.

This is one of our favorite MagSafe wireless chargers. It delivers the maximum 15-watt charging speed possible, sits securely on your desk, and can charge an
Apple Watch too. It doesn't come with a power adapter, but it does include a USB-C-to-USB-C cable.

If you prefer a mount on your dash or windshield and have an iPhone 12 or later, iOttie's Velox Pro Magnetic Wireless Cooling Charger is a great option. The
suction cup attaches to a windshield or dashboard pad (and proved secure in our testing) and the telescopic arm delivers a wide range of movement for the ideal
position. It only maxes out at 7.5 watts for charging, but the USB-C charging cable can be removed when the iPhone is fully charged.
</item 43>

<item 44>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
Plug it in via the USB-C port on your laptop and you'll have access to another USB-C port for passthrough charging, a USB-A port, an HDMI output, and a
headphone jack. It's also fairly compact and thin, so it won't add to much bulk to your laptop.

This is the runner-up to the aforementioned Twelve South StayGo Mini in our guide to Best MacBook Accessories. With support for up to three displays at once
(either DisplayPort or HDMI for each), it's an excellent choice for anyone using multiple monitors to get work done. The dock also packs six USB 3.0 ports (two
on the front, four in the back) and a gigabit Ethernet port. All you have to do is plug in your MacBook for a multi-monitor setup instantly. With an output of
up to 60 watts, you can also the dock to charge your laptop as well. This is also the lowest price we've tracked, so far.

We recommend Satechi's 108-watt wall charger if you own a MacBook Pro.
</item 44>

<item 45>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
If you're a frequent Target shopper, note that the retailer is selling this same bundle with a $75 store gift card for $450.

Xbox Series S

A starter bundle that includes a 512GB capacity Xbox Series S and a three-month subscription to Game Pass Ultimate is currently $240 at Microsoft. The console
by itself has a list price of $300 and three months of access to Xbox's service will set you back $51 after this year's price hike (though the first month is
often just $1 for new members).

Anker accessories sale

A slew of Anker chargers, cables, power adapters and other accessories are on sale for Black Friday at Amazon, with discounts ranging up to 37 percent. The
deals extend to our favorite premium power bank, Anker's Prime 20,000 mAH battery with charging base, which is $130 for the set and its lowest price ever.
</item 45>

<item 46>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon has a bunch of private-label clearance on sale for up to 55 percent off. Want D-cell batteries for $5? Here you go. How about compostable plates for $8?
Giant crayons for $9? A truly hideous fanny pack for $12? The point is, there are 10 pages full of random items to choose from, and all of them are cheap. Go
wild.

Photograph: Amazon

Other Echo Show devices are also on sale, but the Echo Show 8 is our favorite. This product comes with a free trial of Alexa Together, an Amazon service that
aims to replicate the tasks of a caregiver. It usually costs $20 per month. Set a reminder to cancel it if you aren't interested in subsequent charges.

The Echo Studio is the best-sounding Alexa speaker, but it's also pretty expensive. This price matches a low we've seen just once before. It has more powerful
sound in general, but the changes are especially noticeable on the low end.
</item 46>

<item 47>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
If you often use Amazon and plan on picking up new PS5 games, renewing a PlayStation Plus subscription or buying any other content through the PlayStation Store
anyway, it's effectively a bit of free money.

Blink Mini (2-pack)

A two-pack of Blink Mini security cameras has dropped to $40 for Prime Day. That's about $10 more than they went for last Prime Day, but still a decent 38
percent discount. While these cameras are wired, they have most of the same features as the standard wireless Blink cameras including 1080p video recordings and
support for two-way talk and motion alerts.

Google Indoor Nest Security Cam

A slew of Google Nest home security devices are on sale, including the battery-powered Nest Cam that can go inside or outside your home. Typically priced at
$180, the security cam is down to $120 for Amazon's October Prime Day event. The Nest Cam works with smart speakers and displays enabled with Alexa or the
Google Assistant and can last up to seven months depending on how much activity it picks up.
</item 47>

<item 48>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
The nearly identical EKG+ (8/10, WIRED Recommends) has a smooth pour and can hold its temperature for up to an hour before it auto shuts off, although the
2.5-foot cable could stand to be longer.

We go nuts for coffee here on WIRED's Gear Team, and the ingenious AeroPress is one of our favorite portable coffee makers. It makes a damn fine cup of brew. It
also happens to be incredibly easy to use and clean up. This one will make 10 fluid ounces of coffee up to a time, which is about a diner mug's worth.

Best Prime Day Mattress Deals

Helix Midnight Luxe Hybrid Mattress Photograph: Helix

Enter code DEALDAY25 at checkout to get this deal, which includes two pillows. This matches the best price we've seen our favorite mattress reach. The Midnight
Luxe has six layers of foam and individually wrapped inner springs. It's medium-firm and comfortable for almost all sleeping positions.
</item 48>

<item 49>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
In terms of tablets, picking either of the two power bank options we recommend below should be a good fit for what you may have. For reference, all iPads
currently ship with 20 W power adapters, and so far, tablets from other manufacturers like Samsung and Amazon haven’t deviated far from that charging speed.

Whichever you choose, it never hurts to get some extra USB-C-to-USB-C cables. You can get this two-pack at Amazon for $15.99, so you can keep one at home and
then put the other in a bag you bring around during everyday travels.

Best power bank for your Switch

The Nintendo Switch console with detachable Joy-Cons can receive a maximum of 18 W through its USB-C charging port (the Switch Lite is slightly less demanding).
So, the very same compact power bank we recommend for phones and tablets can be used to charge your Switch.

Same note as before: We suggest buying more charging cables than you’ll immediately need (stow one permanently in the bag you frequently use).
</item 49>

<item 50>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
It's been an Engadget favorite for a while thanks to its sequential read speeds of 560MB/s and a standard 2.5-inch design that should make it easy to swap in
for your desktop's or laptop's used-up drive.

Other great deals for after Prime Day

Anker 511 Charger

Anker 511 Charger (Nano 3) $20 $23 Save $3 See at Amazon

New Apple Watches don’t come with power adapters, so if you’re looking for one that can deliver a quick charge, we recommend Anker's 511 (Nano 3) charging
brick. It’s down to $20 which is a mild, $4 discount, but still a welcome price for a worthwhile smartwatch accessory.
</item 50>
=== END ITEM id=603920f3649eb354 ===
