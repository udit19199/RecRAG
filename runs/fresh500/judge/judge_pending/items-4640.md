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

=== ITEM id=da4139756b2ad254 ===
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
Engadget’s 2023 deal roundups highlighted: Meta Quest 2 as an affordable, cordless VR headset with 90Hz LCDs and motion controllers; Roku Streaming Stick 4K at
$30 for Black Friday (40% off), with 4K HDR, Dolby Vision, AirPlay 2 and app-based private listening; previous-gen Fire TV Stick 4K at $23, supporting Dolby
Vision, Atmos and compatible camera feeds; Anker Soundcore Motion+ at
</item 1>

<item 2>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
As with the DualSense deal above, this discount applies to various colors. Typically, we see the gamepad retail between $50 and $60 depending on the colorway.
The Series X/S controller doesn't have the DualSense's advanced haptics and requires AA batteries for power by default — we recommend grabbing a rechargeable
set — but some will always find its shape and asymmetrical joysticks more comfortable. It's also simpler to set up and use on PC.

PS5 + Marvel’s Spider-Man 2 bundle

If you or someone you love hasn’t gotten their hands on a PS5 yet, a new Black Friday bundle pairs the $500 console with the new (and critically acclaimed)
Spider-Man 2 game for no extra cost. The PS5 remains one of the best gaming consoles you can get right now, and we found the open-world game to be even better
than its predecessor in our review. In it, you can swap between playing as Peter Parker and Miles Morales, and it includes expanded combat mechanics.
</item 2>

<item 3>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It performs best in a PC with a PCIe 4.0 motherboard or in a PS5 (with a requisite heatsink). $70 at Amazon (1TB, with heatsink)

The Western Digital WD_Black C50 Storage Expansion Card for Xbox Series X / S consoles is selling for a new low price of $124.99 ($25 off) at Amazon.

Tabletop games

Catan $ 27 $ 49 45 % off $ 27 $ 27 $ 49 45 % off The iconic board game classic that has players strategically competing and trading for resources. $27 at
Amazon$29 at Target

Happy Salmon is selling for just $8.63 ($4 off) at Amazon. The kid-friendly party card game by the Exploding Kittens creators is something you can play to
completion in just a few minutes. It’s a great ice breaker for adults and children alike, getting everyone out of their seats and quickly causing a raucous.
</item 3>

<item 4>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
That’s a whole lot of four-player co-op arcade brawling for not a lot of money.

Consoles, controllers, and accessories

Hallmark’s Nintendo Entertainment System Console Ornament is on sale for $16.16 (about $4 off) at Amazon. The tiny NES replica has a little copy of the Super
Mario Bros. in it, and when you press its power button, it lights up and plays the classic Mario theme with sound effects.

Microsoft Xbox Series X $ 400 $ 500 20 % off $ 400 $ 400 $ 500 20 % off The Xbox Series X is Microsoft’s flagship console, serving as its most powerful (and
biggest) option. While the Series S is aimed at smooth 1440p performance and takes a disc-less approach, the $500 Series X is focused on fast 4K gameplay.
</item 4>

<item 5>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
PS5 Slim + Call of Duty: Modern Warfare III bundle

You can get Call of Duty: Modern Warfare III for free with this $499 PS5 Slim bundle that’s roughly $60 off the price of buying each separately and available at
multiple retailers. Sony announced this new svelte version of its console last month and it’s been popping up sporadically across the internet since then.
Depending on the model you choose, it’ll be up to 24 percent lighter than the standard PS5 and it will take up about 30 percent less space overall.

Nintendo Switch OLED + Super Smash Bros. Ultimate bundle

The main Nintendo Switch deal for Black Friday bundles the $350 Nintendo Switch OLED with a digital copy of Super Smash Bros. Ultimate and a three-month
individual subscription to Nintendo Switch Online for no extra cost. This offer is available at Walmart, Target, GameStop, Best Buy and Nintendo's own online
store. Smash Bros.
</item 5>

<item 6>
Engadget highlighted Sonos’s Black Friday sale, running through Nov. 27, with uncommon discounts: Arc $719 (save $180), Beam Gen 2 $399 (save $100), Ray $223
(save $56), Sub Gen 3 $639, Sub Mini $343, Roam $134, Roam SL $119, Era 100 $199, Amp $599 and Port $399. Sonos products are praised for balanced sound and easy
multi-device integration. Google
</item 6>

<item 7>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 7>

<item 8>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 8>

<item 9>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
The Hue Bridge can be updated to support Matter. The ridiculously fun Yeelight Cube smart lamp is 40 percent off today, $54 at Amazon, with an on-page coupon.
You can also get $15 off additional cubes (regularly $60.99) to complete the modular RGB lamp. The Matter-compatible Cube lamp can double as a digital clock
face, ambient light, RGB color bonanza, or any variation of lighting fun using its interchangeable panel, dot matrix, or spotlight cubes.

Rachio Smart Sprinkler Controller $ 116 $ 150 23 % off $ 116 $ 116 $ 150 23 % off This smart sprinkler controller will stop your irrigation from running before,
during, or after a rainstorm, saving you money and the planet some resources. It’s at one of its lowest-ever prices right now and is super easy to install and
set up. $116 at Amazon

The Wi-Fi Kasa smart outdoor plug is a great option for automating your outdoor holiday lights.
</item 9>

<item 10>
Engadget’s 2023 holiday guides highlighted Apple discounts: a single AirTag was $24 at Walmart and Target. Apple Pencil deals varied by date: on Black Friday,
the first-generation model was $73, second-generation $89, and USB-C $71 at Amazon; by Cyber Monday, the second-generation was $80 and USB-C $71. The Apple TV
4K was $125 at B&H Photo. Engadget praised its 4K/HDR/Dolby
</item 10>

<item 11>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
The Tapo is an RGBWIC gradient light strip with color and tunable white light, dimming, and music sync, and it works over Wi-Fi, so doesn’t need a hub. Read my
review. $35 at Amazon

The quirky SwitchBot smart lock is just $78.99 on Amazon, a 20 percent savings. It’s a great way to add smarts to any existing door lock without even pulling
out a screwdriver. Add the SwitchBot Hub 2, and it will also work with Matter. Read my review.

is just $78.99 on Amazon, a 20 percent savings. It’s a great way to add smarts to any existing door lock without even pulling out a screwdriver. Add the
SwitchBot Hub 2, and it will also work with Matter. Read my review. The newer Google Nest Thermostat is $40 off, selling for $89.99 at Amazon. This shiny
thermostat doesn’t have the advanced learning features of the original Nest, but it gets the basics right.
</item 11>

<item 12>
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
</item 12>

<item 13>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Ember Smart Mugs

Ember Smart Mugs are down to record-low prices for Black Friday — you can pick up a 10-ounce mug for as low as $90, or a 14-ounce cup for as low as $110. These
make great gifts for anyone on your list who may be otherwise hard to shop for, provided they enjoy a hot beverage every now and then. When used with their
companion app, these mugs can keep drinks at an optimal temperature for up to 80 minutes, or even longer if the cup is kept on its charging coaster.

TP-Link Kasa Smart Plug Mini

The smart plug we recommend for most homes is TP-Link's Kasa Smart Plug mini. A four-pack is on sale for $35 which is about $3 more than it sold for during
Amazon's October Prime day sale, :but still a decent $15 savings.
</item 13>

<item 14>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It’s a good option if you’re looking to extend network coverage in your home or add ethernet connectivity to another room.

Streaming device and service deals

Amazon Fire TV Stick 4K (2023) $ 25 $ 50 50 % off $ 25 $ 25 $ 50 50 % off The new Fire TV Stick 4K streams in 4K resolution, as its name suggests, and features
mostly standard specs these days like Wi-Fi 6, Dolby Atmos / Vision, HDR10 Plus, and a 1.7GHz processor. $25 at Amazon

Max (six-month subscription, with ads) $ 18 $ 60 70 % off $ 18 $ 18 $ 60 70 % off Max is offering new and returning customers a six-month subscription to its
ad-supported plan for $2.99 a month instead of $9.99 a month until November 27th.
</item 14>

<item 15>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
The GameSir G7 wired controller for Xbox and PC is on sale for $35.99 ($9 off) at Amazon. It’s a straightforward third-party gamepad, though it also has two
programmable rear buttons, clicky face buttons, and a paintable front shell that is attached with magnets.

for Xbox and PC is on sale for $35.99 ($9 off) at Amazon. It’s a straightforward third-party gamepad, though it also has two programmable rear buttons, clicky
face buttons, and a paintable front shell that is attached with magnets. Another nifty GameSir controller on offer is the T4 Kaleid, which is on sale for $33.59
($8 off). This is the first time the transparent wired controller with RGB lighting has gone on sale. It sports drift-free Hall effect sticks and is compatible
with PC, Nintendo Switch, and Android.
</item 15>

<item 16>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$50 at Best Buy

Google Nest Hub (second-gen) $ 60 $ 100 40 % off $ 60 $ 60 $ 100 40 % off The second-gen Nest Hub is Google’s smallest smart display, with a seven-inch
touchscreen that can automatically adjust itself to the lighting in your room. What’s new in the latest version is its ability to automatically track your sleep
patterns with its Soli radar chip. Read our review. $60 at Walmart

The best gaming deals

Sony InZone H9 $ 245 $ 300 18 % off $ 245 $ 245 $ 300 18 % off The H9 is at the top end of Sony’s InZone gaming headsets. It features active noise cancellation,
compatibility with both PCs and the PlayStation 5, and can simultaneously connect to two devices (one over 2.4GHz wireless and one over Bluetooth).
</item 16>

<item 17>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
A standout is the Ranger Backyard Bundle 2, which is $145 off and down to $320. It includes the company’s most compact fire pit along with its accompanying
shield, stand, lid and shelter. Everything you’d need for an easy setup right out of the box is included in this bundle, and the 2.0-version of the Ranger
includes a removable base plate and ash pan, both of which make the fire pit much easier to clean.

ProtonVPN Black Friday deal

Our favorite VPN service, ProtonVPN, is having a rare sale for Black Friday that brings a monthly subscription down to only $4 for a total of 30 months. That
means you’ll pay $120 for two and a half years of access, which is a pretty good deal. ProtonVPN passed our tests with high marks, but what made it stand out
among other VPN security services was its independently audited no-logs policy, and the fact that the company has proven they don't comply with law enforcement
requests to reveal data.
</item 17>

<item 18>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Just try not to make those salmon so happy you end up with bruised forearms (you’ll see what I mean).

is selling for just $8.63 ($4 off) at Amazon. The kid-friendly party card game by the Exploding Kittens creators is something you can play to completion in just
a few minutes. It’s a great ice breaker for adults and children alike, getting everyone out of their seats and quickly causing a raucous. Just try not to make
those salmon so happy you end up with bruised forearms (you’ll see what I mean). Resource management game Splendor is on sale at Amazon for $19.97 ($25 off),
which is one of its lowest prices. It’s a competitive game set in Renaissance Europe, where you compete with up to three other players to build the best jewelry
business — and it’s a modern tabletop classic.

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily.
</item 18>

<item 19>
The Verge rounded up staff-loved gear still discounted after Black Friday/Cyber Monday, spanning repair tools, travel, home, and pets. Highlights include the
46-piece Tekton electronics repair kit ($22), Anker 321 travel power strip ($15), Sonos Roam speaker ($134), Epicka universal adapter ($20), and ChomChom
reusable pet-hair remover ($25). Staff also praised a ceramic safety cutter, charging station, carry-on backpack, solar string
</item 19>

<item 20>
Engadget’s 2023 Black Friday and Cyber Monday guides highlighted Apple deals. The Mac mini M2 was $100 off at Amazon, B&H Photo, and Best Buy; its M2
performance earned an 86 review score, and a 512GB model was $699 at B&H. Apple TV 4K also had a modest, rare discount; Engadget rated it 94 for speed, its Siri
remote, easy navigation, and HDR/Dolby Vision support.
</item 20>

<item 21>
Engadget highlighted Black Friday deals including Samsung Evo Select microSD cards, a slower, cheaper value pick with a 10-year warranty; PS5 DualSense
controllers in several colors for $50; Xbox Series X/S controllers from $40; a $500 PS5 bundle with Spider-Man 2; and a $499 PS5 Slim bundle with Modern Warfare
III, about $60 off buying separately. Nintendo Switch OLED buyers could get Super Smash Bros. Ultimate and three months of Switch Online free.
</item 21>

<item 22>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
Table of Contents Table of Contents Echo, Fire TV, and Kindle deals Apple deals TV deals Laptop deals Headphone and earbud deals Tablet deals Gaming deals
Speaker deals Vacuum deals Kitchen deals Smart home deals Fitness deals Beauty tech deals Drone deals Camera deals Lego deals Gift card deals

UPDATE: Nov. 27, 2023, 5:00 a.m. EST This post has been updated with all of the latest Cyber Monday deals available at Amazon.

Amazon is dragging out the year's biggest shopping holiday(s) into 11 days of deals.

The retail giant began its Black Friday sale in the early morning of Friday, Nov. 17 (a week ahead of schedule) and was on top of making the switch to Cyber
Monday language in the wee hours of Saturday, Nov. 25. Official Cyber Monday mode, which is currently on through Monday, Nov. 27, includes both a ton of deals
carried over from Black Friday plus some new ones.
</item 22>

<item 23>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
Amazon’s fall Prime Day event is underway. For more deals we recommend across all categories, check out our full roundup here.

Despite what the name might suggest, Amazon’s fall Prime Day event isn’t just a day filled with deals for Prime members. Thanks to competing sales from
retailers like Best Buy and Walmart, everybody can take advantage of steep discounts without needing to pay a monthly premium to join in on the fun.

In some cases, retailers are matching Amazon’s pricing, meaning you can score the same discounts available to Prime members on items like the Kindle Paperwhite
and Echo Pop. There are also terrific deals available on other gadgets, including noise-canceling headphones, tablets, and smartwatches. To make the deal
hunting easier for you, we’ve rounded up all the discounted all of the worthwhile anti-Prime Day deals below.
</item 23>

<item 24>
The Verge’s 2023 kids’ gift guide spans games, toys, tech, creativity, reading, and family activities, with prices from about $9 to $250. Picks include Poetry
for Neanderthals, Disney Illusion Island, Magna-Tiles, Pokémon pajamas, custom face socks, art supplies, a buildable Lego-style mechanical keyboard, kid-safe
headphones, Kindle Kids, Switch devices, an iPad, Echo Dot Kids, Furby, bubble and Nerf blasters
</item 24>

<item 25>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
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
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$245 at Amazon$250 at Best Buy

Seagate Storage Expansion Card (1TB) $ 130 $ 220 41 % off $ 130 $ 130 $ 220 41 % off Proprietary SSD expansion for the Xbox Series X / S consoles. The
plug-and-play drives are designed to be as fast as the Xbox internal SSD and are sold in 512GB, 1TB, and 2TB configurations. $130 at Best Buy

The best TV and streaming device deals

2022 Samsung The Frame TV (55-inch) $ 1000 $ 1500 33 % off $ 1000 $ 1000 $ 1500 33 % off Samsung’s art-inspired 4K TV features a QLED display and an anti-glare
matte display, which provides artwork and photos with qualities that resemble an actual canvas.
</item 27>

<item 28>
Engadget’s 2023 Black Friday picks include smart plugs for adding voice control and automation; a $50 Xbox gift card for $45, plus discounted PlayStation and
Nintendo offers; TP-Link Deco EX75 Wi‑Fi 6E mesh router (two-pack) for $200, its lowest price; Xbox Series X with Diablo IV for $439 at Walmart, or $450 at
Target with a $75 gift card; Xbox Series S with three months of Game Pass Ultimate for $240
</item 28>

<item 29>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
More headphone and earbud deals

Headphones

Earbuds

Tablet deals

Gaming deals

Gaming headsets

Mashable Deals Want more hand-picked deals in your inbox? Sign up for Mashable's daily Deals newsletter. Loading... Sign Me Up By signing up you agree to our
Terms of Use and Privacy Policy Thanks for signing up!

Gaming mice

Gaming keyboards

VR headsets

Meta Quest 2 — $249 $299.99 (save $50.99) + free $50 Amazon credit with code META50 🔥

Speaker deals

Vacuum deals

Cordless vacuums

Robot vacuums and vacuum/mop hybrids

Kitchen deals

Pizza ovens

Sparkling water makers

Toaster ovens

Smart home deals

Note: Echo devices are listed above under "Amazon device and service deals."

Blink

Chromecast

Google Nest

Fitness deals

Smartwatches and fitness trackers

Note: Apple Watches are listed above under "Apple deals."
</item 29>

<item 30>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
That's a $30 discount. Both the USB-C and Lightning models are on sale; the latter is compatible with Apple's iPhone 15 series as well as numerous Android
phones. We gave the Backbone a positive review last year, and we recommend it in our guide to the best gaming handhelds: It's more cramped than a traditional
gamepad, naturally, but it has all the requisite buttons to play modern games, it's extremely easy to set up and it works well for remote streaming from your
console or PC. If nothing else, it's a much better value than the PlayStation Portal.

PlayStation, Xbox and Switch video game sales

If you're all set on the hardware front, a truckload of PlayStation 5, Xbox Series X/S and Nintendo Switch games have dropped in price for Black Friday too.
Both Sony and Microsoft have rolled out holiday sales on their respective digital storefronts, while a number of physical games are down to new lows at Amazon,
Best Buy and others.
</item 30>

<item 31>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
There are frankly too many deals for us to list them all here, but some highlights for PlayStation and Xbox owners include Assassin's Creed Mirage and the
dramatic action-RPG Final Fantasy XVI for $40 each, God of War Ragnarök for $35, Gran Turismo 7 for $30, the rhythm action game Hi-Fi Rush for $22, Marvel's
Spider-Man: Miles Morales and Horizon Forbidden West for $20 each and Halo: The Master Chief Collection for $10. Many of those make our lists of the best PS5
games and best Xbox games.

On the Switch side, the turn-based strategy game Mario + Rabbids Sparks of Hope is on sale for $15, Xenoblade Chronicles 3 and Luigi's Mansion 3 are each down
to $40 and the excellent 2D platformer Donkey Kong Country: Tropical Freeze is down to a new low of $30. There are plenty more games on sale beyond those, and
we expect to see more PC game deals over the course of the week.
</item 31>

<item 32>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It’s just $15.19 ($3 off) right now at Amazon. Razer’s wired Wolverine V2 Chroma has fallen to a new low at Amazon, where you can grab it for just $87.99 ($62
off). The terrific Xbox controller features a total of six remappable buttons — more than any other Xbox controller we’re aware of — along with clicky buttons
and an attractive touch of RGB lighting on the grips.

has fallen to a new low at Amazon, where you can grab it for just $87.99 ($62 off). The terrific Xbox controller features a total of six remappable buttons —
more than any other Xbox controller we’re aware of — along with clicky buttons and an attractive touch of RGB lighting on the grips. The cheaper Razer Wolverine
V2 controller in white with a built-in USB cable and no RGB lighting is also on sale at Amazon, currently at $45.99 ($54 off).

with a built-in USB cable and no RGB lighting is also on sale at Amazon, currently at $45.99 ($54 off).
</item 32>

<item 33>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Amazon does not price match, which is annoying, but it’s tolerable since it often has the lowest prices of all retailers anyway. Amazon only protects the price
on pre-orders that have its “Pre-order Price Guarantee,” which ensures that you’ll pay the lowest amount a product sells for before it’s launched.

Not only does Best Buy match prices from “qualified competitors,” but its site says that most products bought between now and Dec. 30 can be price-matched
through Jan. 13, 2024.

Walmart’s policy says it won’t price match with competitors, nor does it price match for products purchased online that later decrease in price.

Target says that purchases made between Oct. 22 and Dec. 24 can be price-adjusted if the cost lowers in the span of time, and if you show proof of purchase. You
may be eligible for a price match on a purchase, but the rules for submitting documentation vary depending on whether you’re shopping online or in store. It’s
all explained here.
</item 33>

<item 34>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Tile Slim (2022 version) $ 20 $ 35 43 % off $ 20 $ 20 $ 35 43 % off The Tile Slim is as thin as two credit cards, allowing you to stash the simple Bluetooth
tracker in your wallet, passport holder, or luggage. It also features a 250-foot range and, more importantly, compatibility with both Android and iOS devices.
$20 at Amazon$25 at Best Buy

Smart home tech

Meross Smart Wi-Fi Plug Mini (MSS110) $ 18 $ 23 22 % off $ 18 $ 18 $ 23 22 % off With solid performance and support for all of the major smart home platforms,
this affordable Wi-Fi smart plug gives you the basics you need to control non-smart devices for less. It doesn’t have Matter or energy monitoring, but that’s
alright at this price.
</item 34>

<item 35>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
However, it likely won’t be the last opportunity for you to save. As someone who’s been covering deals for The Verge and Polygon for years, I’m shocked by how
often I see these low prices, often spoken of as if they’re a flash in the pan, extending through much of December. That said, it’s more likely that price cuts
on products you want can go by unnoticed unless you’re tracking deals yourself.

Track deals yourself

We love to tell you about great deals. But there’s a limit to the kind of products that we write about, and the ones that we see. If you’re not comfortable
leaving it up to the chance that we’re going to tell you about price cuts on the products you really want, you have the power to track deals with relative ease.

If you only shop on Amazon, CamelCamelCamel remains one of the best tools for tracking price changes and history for products.
</item 35>

<item 36>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Black Friday and Cyber Monday may be in the past, but some sales are still hanging around (although maybe not for long). For more leftover deals we recommend
across all categories, be sure to check out the rest of the Cyber Monday still available here.

Every month or so, we like to ask our staff about their favorite stuff — whether it’s pet toys, travel aids, kitchen gadgets, or straightforward tech. And the
results are usually very different, very interesting, and a lot of fun.

In celebration of the annual post-Thanksgiving sales, we looked through some of our recent “favorites” articles and found deals on a lot of the tech, kitchen
tools, travel aids, and pet toys we like. We thought we’d list a few in case you’ve read about them in the past and thought, “Well, that sort of sounds good,
but it’s a bit pricey.”
</item 36>

<item 37>
The Verge’s 2023 Black Friday roundup highlights kitchen deals. A writer says she uses her toaster oven more than her regular oven, noting newer models may
offer air-frying and convection. Emma Roth recommends the FoodSaver vacuum sealer, discounted 33% to $147 from $220 at Amazon, for removing air and keeping food
fresh—especially useful for storing bulk meat.
</item 37>

<item 38>
2023 WIRED, Engadget, Polygon, and Verge guides covered price-checked deals on TVs, audio, phones, wearables, gaming, smart-home gear, appliances, baby and pet
products, and services. Picks included LG/Samsung OLEDs, Sonos, Switch OLED, Quest 2, Pixel, Apple Watch, Nest displays, cameras, and kitchen appliances. Gaming
roundups compared affordable Xbox, premium Elite/Scuf, and 8BitDo/PDP controllers, plus console
</item 38>

<item 39>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
On sale for just $16 on Amazon, a 36 percent savings, it has two waterproof outlets that work with Alexa and Google Home.

is a great option for automating your outdoor holiday lights. On sale for just $16 on Amazon, a 36 percent savings, it has two waterproof outlets that work with
Alexa and Google Home. If you’re looking for Apple Home support on an outdoor plug, the Meross Outdoor Smart Plug is compatible with Apple Home and is a
two-socket plug that works over Wi-Fi. It’s on sale for $21.75 at Amazon.

is compatible with Apple Home and is a two-socket plug that works over Wi-Fi. It’s on sale for $21.75 at Amazon. The Meross smart garage door controller is down
to $39.99 on Amazon. This lets you control your garage door from anywhere and works with Amazon Alexa, Google Home, and Apple Home. It can work with Liftmaster
and Chamberlain doors with a simple add-on accessory.
</item 39>

<item 40>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Metroid Dread $ 40 $ 60 33 % off $ 40 $ 40 $ 60 33 % off Metroid Dread is the fifth mainline entry in Nintendo’s storied franchise. The 2D side-scroller is a
direct sequel to Metroid Fusion, a Game Boy Advance title from 2002. Read our review. $40 at Amazon (digital)

Cuphead (Nintendo Switch) $ 28 $ 40 30 % off $ 28 $ 28 $ 40 30 % off Inspired by the animated cartoons of the 1930s, Cuphead is a platformer and bullet-hell
game with a stylish nod to old cartoons. It’s also an unforgiving platformer with a high skill ceiling and little room for error. The Nintendo Switch cartridge
version includes the Delicious Last Course DLC expansion, adding Ms. Chalice as a playable character.
</item 40>

<item 41>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Amazon’s fall Prime Day event is underway. For more deals we recommend across all categories, check out our full roundup here.

Amazon Prime Day is one of the best times of the year to save on a wide variety of video games. Titles released in the last few months are getting some decent
discounts (which still beats paying full price), and many older games from the last few years fall to their best bargain-bin prices (which is great for stocking
up on those “Man, I’ve been meaning to get around to that one” games).

Related The best October Prime Day deals available on Day 2

Here, we’ll go over all the best gaming deals we can scrounge up during Prime Big Deal Days across PlayStation 5, PS4, Xbox Series X / S, Nintendo Switch, and
PC. We’re also on the lookout for hardware deals on things like controllers, streaming peripherals, and the consoles themselves.
</item 41>

<item 42>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$59 at Amazon

Storage for consoles and PCs

A massive 1TB SanDisk Extreme microSD card is now $89.99 $79.99 ($13 off) at Amazon. That can store a whole lot of games on a Steam Deck or Nintendo Switch.

Samsung Evo Select microSD card (512GB) $ 30 $ 40 25 % off $ 30 $ 30 $ 40 25 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $30 at Amazon

Western Digital WD_Black SN850X SSD $ 70 $ 180 61 % off $ 70 $ 70 $ 180 61 % off The WD_Black SN850X is one of the fastest M.2 drives around, with a sequential
read speed of up to 7,300 MB/s and a write speed of up to 6,600 MB/s.
</item 42>

<item 43>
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
</item 43>

<item 44>
Engadget’s 2023 Black Friday roundup highlights early deals, with prices potentially dropping further but no guarantee; the list will be updated. Apple’s
9th-gen iPad (64GB) is a record-low $230 at Amazon and Target, offering a 10.2-inch screen and A13 chip but an older design and limited storage. Other deals
include the 10th-gen iPad for $399.99, Kindle Oasis for $199.99, and third-gen Echo Show 5
</item 44>

<item 45>
Polygon’s Dec. 9, 2023 roundup highlights weekend gaming deals: Amazon sells $50 Xbox gift cards for $45; Target cuts three-month Game Pass Ultimate
subscriptions from $49.99 to $44.99, including access to games such as Hi-Fi Rush, Cocoon, Venba, and Starfield. Woot offers the 8BitDo Xbox Arcade Stick for
$74.99, down from $119.99—a best-ever price for fighting-game fans.
</item 45>

<item 46>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The Evo Select is our "best value" pick: It's slower than the other two, but it's cheaper, and its losses won't be hugely noticeable in devices that can't take
advantage of the extra performance such as the Switch. Each card comes with a 10-year warranty.

PlayStation DualSense Wireless Controller

Amazon, Walmart, PlayStation Direct and several other retailers have discounted a bunch of PlayStation DualSense controllers ahead of Black Friday, including
many of the colorways that typically go for $75. You can pick up Cosmic Red, Starlight Blue, Nova Pink and other models for $50 each, which is just about a
record-low price. These controllers work with the PS5 as well as PC, and they sport adaptive L2 and R2 triggers, haptic feedback and a built-in mic array.

Xbox Wireless Controller

If you need a spare gamepad for your Xbox, meanwhile, official Xbox Series X/S Wireless Controllers are as low as $40 at Microsoft and Best Buy.
</item 46>

<item 47>
The Verge’s 2023 Black Friday roundup highlights tech and useful gifts under $25: AirTag ($24), Anker 30W charger ($16), Tile trackers ($20–25), smart plugs
($15–18), Echo Glow ($17), Fire TV Stick 4K ($25), Hulu for a year ($12), Max for six months ($18), 512GB microSD ($25), and assorted accessories, games,
lights, and gadgets. Engadget’s broader roundup adds
</item 47>

<item 48>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
It's our top pick in our best microSD card guide because it was the most consistent of the ones we tested, with some of the best overall speeds and all of the
important ratings that a good card should have: U3, V30 and A2. It'll be a great pick for your tablet, smartphone or Nintendo Switch, and it comes with a
full-sized adapter in case you need to use it with a camera or connect it to your computer.

Backbone One

The Backbone One is a well-built gamepad that snaps around the sides of your phone and works immediately with just about any game that supports controller
input. It’s also convenient for cloud streaming games from a console or PC. Right now both its USB-C and Lightning models are down to $70, which is $30 off.
That’s not an all-time low, but discounts on the device are relatively uncommon. We gave the One a positive review last year, and we currently highlight it in
our guide to the best handheld gaming systems.
</item 48>

<item 49>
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
</item 49>

<item 50>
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
</item 50>

<item 51>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
Email (required) Sign up By submitting your email, you agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy
and Terms of Service apply.
</item 51>

<item 52>
WIRED’s October Prime Day and holiday deal guides cover discounted baby gear, strollers, scooters, mattresses, appliances, kitchen tools, vacuums, air
purifiers, pet products, and smart-home devices, highlighting tested value and key trade-offs. The Verge recommends rice cookers and toaster ovens, including
Zojirushi models. Daye launched a £99 mail-in tampon-based STI test. Teenage Engineering’s $299 K.O. II is an approachable
</item 52>

<item 53>
Shop 200+ Walmart doorbuster deals for Black Friday (Mashable, 2023-11-25T01:13:44+00:00)
Speaking of which, the app gives you access to 40+ daily live and 15,000+ on-demand connected fitness classes. The $297 Black Friday cost even includes a 30-day
free trial of Echelon Premier membership to get you started.

More fitness deals

Toys and gift deals

Why we like it

In days gone by, Walmart's Black Friday sale was full of 40% or higher discounts, but the era of the doorbuster deal is ending. And that's why it's so
refreshing to see a full 50% discount on a popular item like this. The LEGO Star Wars line includes tons of great gift ideas for fans of all ages, from Jedis to
Padawans. This building kit of The Child, aka Baby Yoda, is just begging to live on your office desk.

More deals on toys and gifts
</item 53>

<item 54>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It streams in 4K, supports HDR color, and is compatible with Alexa.

Games and gaming accessories

Mass Effect Legendary Edition $ 12 $ 60 80 % off $ 12 $ 12 $ 60 80 % off A compilation of the first three Mass Effect games repackaged and optimized for 4K with
reduced load times, improved performance, and various gameplay tweaks. $12 at Amazon (Steam code)

Samsung Evo Select microSD card (512GB) $ 25 $ 35 29 % off $ 25 $ 25 $ 35 29 % off This Samsung Evo Select microSD card offers 512GB of extra storage for a
Nintendo Switch, Steam Deck, or Asus ROG Ally at a good price point. $25 at Amazon

Staff favorites and miscellaneous tech

ChomChom pet hair remover $ 20 $ 32 38 % off $ 20 $ 20 $ 32 38 % off The ChomChom is a reusable cat and dog hair remover that works great for furniture.
</item 54>

<item 55>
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
</item 55>

<item 56>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $10+ Amazon We’re Not Really Strangers Toys R Us

Kit Adam mechanical keyboard Building a mechanical keyboard is a hobby oft-enjoyed by nerdy adults, but what if you could build one with Legos? The Kit Adam by
KBDcraft is just that: a hot-swappable 60 percent board with a case constructed of Lego-style bricks. Not only does that make it simple and fun to build
together but it also makes it infinitely customizable with your pieces.

Price: $99.99 KBDcraft

BuddyPhones Cosmos Plus Headphones built for kids are low key some of the best gadgets parents can own. They come in handy while doing homework and can go a
long way in keeping things a little less hectic during screen time, especially in the car. The noise-canceling BuddyPhones Cosmos Plus feature both wireless and
wired connectivity, an included case, shareable audio, and — most importantly — a volume limiter to protect young ears.

Price: $79.90+ Amazon Walmart BuddyPhones

The Super Mario Bros.
</item 56>

<item 57>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
The PDP Victrix BFG Wireless Controller for PlayStation 5, PS4, and PC in its Call of Duty: Modern Warfare II-branded black-and-gold design is on sale at Amazon
for $169.99 ($30 off). I know this controller looks very Extra (and it is), but it’s a very versatile DualSense alternative if you like FPS and fighting games.
It’s got multi-stage hair triggers, and its sticks and face buttons can be swapped out for an Xbox-style layout or as a six-button fightpad.

Verge Deals on X (formerly known as Twitter) / Join more than 51,000 followers and keep up with the best daily tech deals with @vergedeals Follow us!

Wireless gaming headsets, Laptops, and PC accessories

Asus ROG Flow Z13 $ 893 $ 1300 31 % off $ 893 $ 893 $ 1300 31 % off The ROG Flow Z13 is a gaming tablet with a detachable keyboard, kickstand, and plenty of
chops for QHD gaming.
</item 57>

<item 58>
Google’s second-generation Nest Hub is discounted to $50 at Target and Walmart for Black Friday (also listed at $60 at Walmart and $50 at Best Buy during
October’s sale). The compact, seven-inch Google Assistant display is a top-rated pick (89/100), adjusts to room lighting, and uses Soli radar for sleep
tracking; it has no camera, which may appeal to privacy-conscious users. Sony’s InZone H9 gaming headset is also $245, 18% off.
</item 58>

<item 59>
Engadget’s Black Friday roundup highlights the Backbone One mobile controller at $70, $30 off (an all-time low for USB-C); both USB-C and Lightning models are
on sale. Numerous games are discounted: examples include Final Fantasy XVI and Assassin’s Creed Mirage for $40, God of War Ragnarök for $35, and Switch titles
Mario + Rabbids Sparks of Hope for $15 and Donkey Kong Country: Tropical Freeze for $30. Nintendo may reveal its next console in
</item 59>

<item 60>
Engadget’s November 2023 Black Friday roundup highlighted Echo Show discounts: Show 8 at a record-low $105 (normally $150) and Show 5 at $40 (normally $70),
both with a free smart bulb; Show 5 plus Ring doorbell cost $65, and Show 10 was $160. October Prime Big Deal Days featured discounts across Amazon devices,
tech, home, travel, and toys. Most deals required Prime, but competing retailers offered discounts and price matches
</item 60>

<item 61>
The Verge’s Oct. 10 Prime Day roundup highlights smart-home deals: a two-outlet, waterproof outdoor plug with Alexa and Google Home support for $16 (36% off);
Meross’s two-socket Wi-Fi outdoor plug with Apple Home support for $21.75; and Meross’s garage controller for $39.99, compatible with Alexa, Google Home, and
Apple Home. MyQ Chamberlain Smart Garage Control is $22, down 27%. Aqara devices
</item 61>

<item 62>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
If you're a frequent Target shopper, note that the retailer is selling this same bundle with a $75 store gift card for $450.

Xbox Series S

A starter bundle that includes a 512GB capacity Xbox Series S and a three-month subscription to Game Pass Ultimate is currently $240 at Microsoft. The console
by itself has a list price of $300 and three months of access to Xbox's service will set you back $51 after this year's price hike (though the first month is
often just $1 for new members).

Anker accessories sale

A slew of Anker chargers, cables, power adapters and other accessories are on sale for Black Friday at Amazon, with discounts ranging up to 37 percent. The
deals extend to our favorite premium power bank, Anker's Prime 20,000 mAH battery with charging base, which is $130 for the set and its lowest price ever.
</item 62>

<item 63>
Mashable’s Nov. 27 roundup featured 200+ Amazon Cyber Monday deals, combining Black Friday offers with new discounts. Amazon’s 11-day sale began Nov. 17; Cyber
Monday deals ran through Nov. 27, with the list updated frequently and sold-out offers noted. Categories included Amazon devices, Apple, TVs, laptops,
headphones, tablets, gaming, home, fitness, cameras, and more. Highlights included an Echo Show for under $40, Audible Premium Plus for
</item 63>

<item 64>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Samsung microSD card sale

If you need a new microSD card for your Nintendo Switch, Steam Deck or GoPro, a trio of Samsung microSD cards we recommend are also down their lowest prices to
date. The 128GB version of the Samsung Pro Plus is down to $11 at Amazon, B&H, Best Buy and others, while the 256GB and 512GB models are down to $18 and $32,
respectively. Beyond that, the 256GB Samsung Evo Select is on sale for a new low of $15 and the 256GB Samsung Pro Ultimate is available for $25.

The Pro Plus is the top overall pick in our microSD card buying guide, as it consistently ranked among the fastest cards we tested despite its relatively
affordable price tag. The Pro Ultimate offers faster read speeds, so it could be worth the step up if you often move files between your card and a computer.
</item 64>

<item 65>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
It’s hard to tell if this is a record-low price, but considering the standard V15 Detect is going for between $650 and $750 across the internet, we consider
this to be a good deal. In addition to its strong cleaning power, the V15 Detect has a laser-powered optic cleaner head that illuminates the floor before you as
you’re cleaning so you can see dust and grime more clearly. It also has a piezo sensor, which sizes and counts dust particles as you clean and shows you that
information on its LCD display.

Amazon Echo Black Friday sale

Almost the entirety of Amazon's Echo speaker lineup is on sale for Black Friday, with most bundled alongside a TP-Link Kasa smart bulb for no extra cost.
</item 65>

<item 66>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$30 at Amazon (physical)

Mario + Rabbids Sparks of Hope $ 30 $ 60 50 % off $ 30 $ 30 $ 60 50 % off Mario + Rabbids Sparks of Hope is an excellent turn-based strategy game that pairs
classic Mario characters with the chaotic Rabbids for an encore performance. $30 at Amazon

Mario Golf: Super Rush on the Switch is selling for $39.99 ($20 off) in either physical cartridge or digital form at Amazon.

on the Switch is selling for $39.99 ($20 off) in either physical cartridge or digital form at Amazon. Super Mario Maker 2 for the Nintendo Switch is also $39.99
($20 off) at Amazon for the physical or digital versions. Enjoy some of the most punishing Mario levels in existence (care of the vibrant community’s
user-created stages) for the lowest price around.
</item 66>

<item 67>
Engadget highlighted two Black Friday deals: Amazon’s Fire TV Stick Lite is $16, near its record-low price, with HD streaming and an Alexa remote. The newer
Fire TV Stick 4K Max is $40, discounted $20, and supports 4K HDR and Wi‑Fi 6. Sony WH‑1000XM5 headphones are $328 at Amazon, B&H and other retailers—about $70
off list, though not an all-time low.
</item 67>

<item 68>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Plugs like these are a simple way to add some smart capabilities to any home, letting you turn on lights with just your voice, set automated schedules and
routines that are triggered by other activities. These would make a great stocking stuffer for anyone you know who's curious about smart home connectivity but
hasn't yet taken the plunge.

Xbox gift card

You can pick up a $50 Xbox gift card for $45 right now at Amazon and Target, a digital item that would make a good gift for a gamer who’s otherwise hard to shop
for. This card can be used on a number of things, including game downloads, in-game purchases, membership costs like Xbox Game Pass and more. If you or a loved
one is loyal to a different console, there are other digital gift cards on sale, too. A $70 PlayStation Plus gift card is going for $63 right now, while a
12-month Nintendo Switch Family plan is slightly discounted from $35 to $32.
</item 68>

<item 69>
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
</item 69>

<item 70>
The Verge’s Oct. 10, 2023, Prime Day smart-home deals include the Yeelight Cube modular, Matter-compatible RGB lamp for $54 (40% off, with an on-page coupon)
and $15 off additional cubes. Rachio’s smart sprinkler controller is $116, 23% off, and can pause watering around rain. Kasa’s Wi-Fi outdoor smart plug can
automate holiday lights. The Hue Bridge can be updated to support Matter.
</item 70>

<item 71>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$16 at Amazon

Dbrand leather phone skins $ 24 $ 35 31 % off $ 24 $ 24 $ 35 31 % off Dbrand’s leather skins add a little grip to the back of a slick phone, but they’re mostly
a style choice. They’re high quality and non-damaging. $24 at Dbrand

EWA’s MagOne magnetic phone grip is on sale for $15.99 ($4 off) at Amazon. It’s a grip and kickstand in one, making bigger phones a little more wieldy without
getting in the way of MagSafe charging.

is on sale for $15.99 ($4 off) at Amazon. It’s a grip and kickstand in one, making bigger phones a little more wieldy without getting in the way of MagSafe
charging. You can buy Uni’s 10-foot USB-C to USB-C cable for $7.99 ($12 off) at Amazon.
</item 71>

<item 72>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Then you have Best Buy’s My Best Buy Plus and Total memberships, costing $49.99 and $179.99, respectively. As for what each offers, check out Best Buy’s page
that spells it all out. This page details all of the exclusive deals, which can help you quickly recoup the cost of the membership.

Amazon Prime members get free games and DLC all year

Amazon offers freebies for Prime members ’round the calendar year, not just during the holiday months. Those offerings expire over time and new ones are added,
and Amazon’s suite of giveaways has improved over time.

We collect all of the latest free games and DLC that Amazon is giving away right here. To give you a taste, Rage 2, Star Wars: Knights of the Old Republic, and
Doom 3 are some of what’s up for grabs right now.

You’ll get price matching if you shop at the right time

Some major retailers are ensuring price protection on purchases right now.
</item 72>

<item 73>
The Verge’s October Prime Day gaming deals include the Jsaux Steam Deck Mod Case for $24 (20% off), with a kickstand, removable lid, and mounts for accessories;
a Jsaux 45W USB-C charger for $15.19; Sony’s wired InZone H3 gaming headset for $58 (42% off) at Amazon or $60 at Best Buy; and Elgato’s six-key Stream Deck
Mini for $59 (26% off).
</item 73>

<item 74>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$21 at The Verge Store

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily. Email (required) Sign up By submitting your email, you
agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 74>

<item 75>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
Yes, but its hydrating powers are well known. If you’ve got a skincare aficionado in your life, trust me, they’ll thank you.

is viral all over skincare TikTok and discounted to a mere $13.99. Is it a lil’ icky? Yes, but its hydrating powers are well known. If you’ve got a skincare
aficionado in your life, trust me, they’ll thank you. Hasbro’s Jenga: Super Mario Edition is selling for $14.99 ($7 off) at Amazon. The unique twist on the
classic block building game has you trying to scale the tower as Mario, Luigi, Peach, and Toad to defeat Bowser.

Verge merch Black Friday sale $ 21 $ 30 30 % off $ 21 $ 21 $ 30 30 % off Our merch store is running a Black Friday / Cyber Monday sale with 30 percent discounts
on all shirt designs, 40 percent off on mugs, and more.
</item 75>

<item 76>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $79.90+ Amazon Walmart BuddyPhones

The Super Mario Bros. Movie – Van Playset It’s been a big year for Mario. Nintendo’s lovable Italian has a new movie and a new Nintendo Switch game in Super
Mario Bros. Wonder. If the tykes still can’t get enough of everyone’s favorite plumber, however, then the Super Mario Bros. Movie Van Playset may scratch that
itch — that is, until it’s time to rewatch the movie for the 100th time.

Price: $9.99+ Amazon Walmart GameStop

Kindle Kids (2022) The latest Kindle Kids offers young readers a sharp 6.2-inch display with adjustable front lighting, USB-C charging, and a battery that can
last for weeks on a single charge. The best part of Amazon’s kid-ified ebook reader, however, is that it’s ad-free and comes with a two-year warranty against
accidental damage, not to mention access to a ton of age-appropriate content.
</item 76>

<item 77>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
TP-Link Deco EX75 Wi-Fi 6E mesh router

TP-Link’s Deco EX75 mesh router system with two beacons is $100 off and down to a record low of $200. This is our top pick for a Wi-Fi 6 mesh router system, and
the two-pack should cover up to 5,500 square feet with stable connectivity. When we tested the three-pack, we were impressed by how well the system balances
power with user friendliness. Its network is reliable and fast, and its companion app is easy to use and clearly shows you things like all of the devices
connected to your network, current speeds and more.

Xbox Series X

The Xbox Series X bundled with Diablo IV is down to $439 from Walmart. The console itself has a list price of $500 and the game is typically listed between $40
and $70, so this is like getting a $60 discount on the console plus a free copy of the huge action-RPG.
</item 77>

<item 78>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It doesn’t have Matter or energy monitoring, but that’s alright at this price. $18 at Amazon (two-pack, with on-page coupon)

Amazon Smart Plug $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Amazon’s apt-titled Smart Plug doesn’t require a hub and lets you add Alexa functionality to any
outlet, allowing you to control a range of devices with just your voice. $15 at Amazon$15 at Best Buy

Amazon Echo Glow $ 17 $ 30 43 % off $ 17 $ 17 $ 30 43 % off The Amazon Echo Glow is a multicolored smart lamp for children, one that can cycle through colors
and function as an Alexa-enabled sleep timer if needed. $17 at Amazon

TP-Link’s RE315 Wi-Fi extender is on sale for just $24.99 ($25 off), matching its best price to date.
</item 78>

<item 79>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$400 at Amazon (refurbished)

Jsaux Mod Case for Steam Deck $ 24 $ 30 20 % off $ 24 $ 24 $ 30 20 % off A protective modular case system for Valve’s Steam Deck. It consists of a base case
with grippy texture, a built-in kickstand, a removable lid, and a rear mounting system that can attach a power bank using an adjustable strap or Jsaux’s add-on
cooling fan. $24 at Amazon

Jsaux’s 45W USB-C charger with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a
Nintendo Switch or just about any USB-C phone or tablet. It’s just $15.19 ($3 off) right now at Amazon.

with a five-foot cable and included right-angle adapter may be designed for the Steam Deck, but it’s also a great charger for a Nintendo Switch or just about
any USB-C phone or tablet.
</item 79>

<item 80>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is currently available via gift card at Amazon and
Walmart for $71.89 ($8 off).

. In addition to offering all the same benefits as the Switch Online membership, it also grants access to Game Boy Advance, Sega Genesis, and Nintendo 64 games,
as well as DLC content for some titles. Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is
currently available via gift card at Amazon and Walmart for $71.89 ($8 off). Alternatively, you could buy a gift card to a store like GameStop (Amazon,
GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.

Gifts for the adventurers and globe-trotters

Is your giftee in dire need of a screen break?
</item 80>

<item 81>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
It sports drift-free Hall effect sticks and is compatible with PC, Nintendo Switch, and Android.

8BitDo Ultimate Bluetooth Controller $ 56 $ 70 20 % off $ 56 $ 56 $ 70 20 % off The 8BitDo Ultimate Bluetooth Controller comes with its own charging dock,
features remappable controls, and is compatible with the Nintendo Switch, Steam Deck, and Windows PCs thanks to its Bluetooth and 2.4GHz connectivity. Unlike
the 2.4GHz-only version, it features drift-free Hall effect sticks. $56 at Amazon (black)

The RGB-ified PowerA Spectra Infinity Enhanced Wired Controller for Xbox and PC is on sale at Amazon for $29.99 ($15 off). In addition to its colorful lights,
it’s one of the cheapest controllers around to sport hair trigger lockouts.

for Xbox and PC is on sale at Amazon for $29.99 ($15 off). In addition to its colorful lights, it’s one of the cheapest controllers around to sport hair trigger
lockouts.
</item 81>

<item 82>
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
</item 82>

<item 83>
The Verge’s October Prime Day gaming deals (Oct. 10, 2023) include the PDP Victrix BFG wireless controller for PS5, PS4, and PC, discounted to $169.99 ($30
off). Its modular sticks and buttons support Xbox-style or six-button fightpad layouts, with multi-stage hair triggers. The Asus ROG Flow Z13 gaming tablet is
$893, down from $1,300 (31% off).
</item 83>

<item 84>
The best October Prime Day gaming deals (The Verge, 2023-10-10T12:30:00+00:00)
$893 at Amazon

Sony InZone H3 $ 58 $ 100 42 % off $ 58 $ 58 $ 100 42 % off The InZone H3 is the wired (3.5mm / USB-A) model in Sony’s latest lineup of gaming headsets, which
are compatible with both PlayStation and PC. You can customize the audio profile of InZone headsets with the InZone companion app and Sony’s Spatial Sound
Personalizer. $58 at Amazon$60 at Best Buy

Elgato Stream Deck Mini $ 59 $ 80 26 % off $ 59 $ 59 $ 80 26 % off Elgato’s Stream Deck Mini is a smaller, six-key version of its popular macro pads. Its LCD
keys can be customized to offer quick one-button macros during a livestream, or it can simply control shortcuts on your computer and connect to your smart home.
</item 84>

<item 85>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
$130 at Amazon

Smart speakers and displays

Echo smart speaker (fourth-gen) $ 55 $ 100 45 % off $ 55 $ 55 $ 100 45 % off The best Amazon Alexa smart speaker, thanks to its excellent sound, nice design,
and built-in smart home hub, the Echo (fourth-gen) is a great way to get started with the smart home. Along with being a smart speaker it’s also a Matter
controller, Thread border router, and Zigbee bridge, so it can connect all your gadgets to your smart home. $55 at Amazon

Smart lighting, locks, and more

TP-Link Tapo L930-5 smart light strip $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off A great price for a great smart light strip that works with every smart home
platform including Apple Home.
</item 85>

<item 86>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
This is key because the loose sockets of older buildings reject the beautiful convenience of folding prongs. There are more than enough sockets for one person,
and with some finagling (and maybe an extra charging brick), it can accommodate two people’s devices.

If you’re traveling overseas, don’t forget to purchase a different plug type for the region you’re going to or pack an adapter.

A portable smart speaker

Brandon Widder, senior commerce editor

Sonos Roam $ 134 $ 180 26 % off $ 134 $ 134 $ 180 26 % off The Sonos Roam is a truly portable Sonos speaker with a rugged design that’s built to withstand the
elements. It also features wireless charging and supports AirPlay 2, Alexa, and Google Assistant. $134 at Best Buy$134 at Sonos

For the longest time, my go-to portable speaker for camping and backpacking was the Ultimate Ears Roll 2.
</item 86>

<item 87>
Polygon’s weekend deals roundup highlights Steam discounts on contenders and winners from the past nine Game Awards, including *Hi-Fi Rush*, praised for its
humor and soundtrack. The Xbox Series X is back at its Black Friday price of $349.99 at Walmart and Amazon—$150 off—with no bundled game. Other featured savings
include a sitewide Blu-ray sale from The Criterion Collection.
</item 87>

<item 88>
WIRED’s 2023 Walmart Cyber Monday guide highlights handpicked, year-round-tested products, with discounts judged against recent retailer prices. Picks include a
Nintendo Switch OLED bundle with *Super Smash Bros. Ultimate* and three months of online membership; capable everyday laptops; Sony’s immersive-feedback
DualSense controller; LG’s portrait-oriented DualUp monitor; and a 4.5-quart stand mixer suited to baking. The guide also covers home and kitchen, TVs, fitness
trackers, headphones, smart-home
</item 88>

<item 89>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon-branded products range from home essentials like paper towels and batteries to snacks, office supplies, over-the-counter medicines, and more. This deal
is an easy way to stock up on frequently-used items for cheap.

Gift card deals are only worthwhile if you'd be spending the money anyway. With brands like Doordash, Instacart, Fandango, and more featured in this sale,
chances are you can find a worthy discount. Each card has a unique coupon code listed on the product page. Enter it during checkout to save.

Photograph: Amazon

Amazon devices are almost always going on sale, but this is an especially nice deal since it comes with a free smart plug that typically sells for about $20. It
isn't the same exact model, but a similar Kasa plug is the top pick in our Best Smart Plugs guide. The Echo Dot (5th Gen) is one of our favorite Alexa speakers.
You can use the included smart plug to do things like ask Alexa to turn off your box fan or turn on a lamp.
</item 89>

<item 90>
The Verge’s October 2023 deal roundup featured games including Mario + Rabbids Sparks of Hope for $30, Mario Golf: Super Rush and Super Mario Maker 2 for $39.99
each, Metroid Dread for $40, and Cuphead for $28 with DLC. Xbox Series X was $400; Xbox storage cards started at $130, with a WD_Black 1TB card for $124.99.
Board-game deals included Catan ($27), Happy Salmon
</item 90>

<item 91>
2023 WIRED, Engadget, Polygon and Verge guides tracked Prime Day, Black Friday and Cyber Monday deals across tech, gaming, home and gifts, with price checks,
shipping deadlines and price matching. Sony headphones stood out: XM5 at record-low $328, XM4 at $248; AirPods Pro cost $169–189. Other picks included OLED TVs,
Sonos, Switch OLED, Quest 2, Apple and Samsung devices, and gaming controllers. Walmart promoted 180
</item 91>

<item 92>
The 2023 WIRED, Engadget, Polygon, and Verge deal guides covered TVs, audio, phones, wearables, gaming, smart-home gear, and services, with discounts checked
against recent prices. Standouts included LG C3 and Samsung OLED TVs, Sony X90L, Sonos Arc/Beam, JBL Atmos soundbars, and Roku Streambar. Other picks ranged
from Switch OLED, Quest 2, Pixel devices, and Apple Watch to smart displays, thermostats
</item 92>

<item 93>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
OtterBox Fast Charge Power Bank

OtterBox Fast Charge Power Bank 15,000 mAh $36 $45 Save $9 See at Amazon

The OtterBox Fast Charge Power Bank is currently just $36 for the 15,000mAh capacity model, which is the version we tested and recommend in our portable battery
guide. This pack looks sharp and delivers a fast and reliable charge via USB-C or USB-A.

SanDisk 128GB microSDXC Card for Nintendo Switch

SanDisk 128GB microSDXC-Card Licensed for Nintendo-Switch $18 $31 Save $13 See at Amazon

If you need more room on your Switch, SanDisk's officially licensed microSDXC card is a good pick, particularly when it’s on sale. Right now a 128GB model is
within a dollar of its all-time low at just $18.
</item 93>

<item 94>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Sonos Black Friday sale

Photo by Devindra Hardawar / Engadget Sonos Beam (Gen 2) $399 $499 Save $100 While not an all-time low, this is a rare discount on the top midrange pick in our
soundbar buying guide. Several other Sonos speakers and home theater devices are also on sale. $399 at Sonos

Sonos has kicked off its Black Friday sale for the year, bringing a range of discounts on smart speakers and home theater gear. The deals include the flagship
Sonos Arc soundbar down to $719, which is a $180 discount. The mid-range Sonos Beam (Gen 2) and the more basic Sonos Ray are also on sale for $399 and $223,
respectively; that's a $100 drop for the former and a $56 drop for the latter. All three devices are recommendations in our guide to the best soundbars.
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
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Smash Bros. Ultimate was released way back in 2018, so it's hard to call this an amazing deal, but the game remains one of the console's best and still
typically retails between $50 and $60 on its own. The Switch Online sub, meanwhile, goes for $8. If you're late to the Switch bandwagon, you could do much worse
for a free pack-in game — but keep in mind that Nintendo is expected to unveil its next console at some point in 2024.

Backbone One

Photo by Mat Smith / Engadget Backbone One $70 $100 Save $30 Both the USB-C and Lightning versions of this recommended mobile game controller are 30 percent off
for Black Friday. For the former, that's an all-time low. $70 at Amazon

The Backbone One mobile game controller is down to $70 at Amazon, Target, Backbone's online store and other retailers. That's a $30 discount.
</item 96>

<item 97>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
$20 at Amazon

Epicka universal travel adapter $ 20 $ 25 20 % off $ 20 $ 20 $ 25 20 % off Epicka’s universal travel adapter is an all-in-one adapter that includes four
different plugs that cover over 150 countries. $20 at Amazon

Nothing beats a family Nerf war, and the best way to do it is with a six-pack of single-shot Nerf MicroShot blasters , which is going for just $19.99 ($13 off)
at Amazon. Each derringer-style blaster loads and fires one dart, requiring you to pick your shots carefully before having to reload.

, which is going for just $19.99 ($13 off) at Amazon. Each derringer-style blaster loads and fires one dart, requiring you to pick your shots carefully before
having to reload. Love Letter is on sale at Amazon for $6.29 (around $9 off).
</item 97>

<item 98>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
It’s another Prime Day — or Prime Big Deal Days, in Amazon parlance — which means another day to save a dollar or two on some great new gear for your smart
home. Whether you’re looking for a robot helper to clean your floors, an extra set of eyes to watch over your property, or another smart speaker to bark
commands at Amazon’s Alexa voice assistant, there are some good bargains to be had during Amazon’s fall Prime Day event.

As usual, robot vacuums are seeing some decent sales, including on the top-of-the-line models that don’t see discounts as often as the rest of the bunch. (My
advice is to never buy a bot that’s not on sale because they’re always on sale.) Ecovacs’ newest flagship robot vacuum, the X2 Omni, launched last week and is
already $200 off. I’ve started testing it, and it’s an impressive machine; its square shape gives it the advantage of getting into corners better than most
rounder bots.
</item 98>

<item 99>
Mashable highlights Walmart’s 200+ Black Friday doorbusters, including Apple AirPods Pro (2nd gen), praised for excellent sound and noise cancellation (up to
six hours per charge); an onn. tablet for under $30 for basic reading and video; and Apple’s entry-level smartwatch at a record-low price, 28% off. Gaming deals
include Meta Quest 2 (128GB) for $249, plus $50 store credit. The JBL Charge portable speaker
</item 99>

<item 100>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 100>
=== END ITEM id=da4139756b2ad254 ===
