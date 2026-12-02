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

=== ITEM id=8a126f1d0ab2f509 ===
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
WIRED’s October Prime Day roundup highlights a fast phone with a bright 120-Hz AMOLED display, strong speakers and battery life, but only IP64 protection.
Ugreen’s compact 25,000-mAh, 145-W power bank can deliver 100 W and 45 W simultaneously. Anker picks include a compact MagSafe, AirPods and Apple Watch charging
station, plus the 24,000-mAh 737 power bank, which recharges in an hour,
</item 1>

<item 2>
WIRED highlights Apple-accessory deals: OtterBox offers up to 25% off, including durable cases and chargers; Peak Design’s secure bike/scooter mount requires a
SlimLink case, and its car vent mount is also discounted. Prime Day picks include a sturdy automatic-clamping car mount, Zagg’s privacy screen protector,
discounted Casetify cases (not iPhone 15 models), OtterBox accessories, Case-Mate Blox cases, four-pack AirTags, and durable
</item 2>

<item 3>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
OtterBox Fast Charge Power Bank

OtterBox Fast Charge Power Bank 15,000 mAh $36 $45 Save $9 See at Amazon

The OtterBox Fast Charge Power Bank is currently just $36 for the 15,000mAh capacity model, which is the version we tested and recommend in our portable battery
guide. This pack looks sharp and delivers a fast and reliable charge via USB-C or USB-A.

SanDisk 128GB microSDXC Card for Nintendo Switch

SanDisk 128GB microSDXC-Card Licensed for Nintendo-Switch $18 $31 Save $13 See at Amazon

If you need more room on your Switch, SanDisk's officially licensed microSDXC card is a good pick, particularly when it’s on sale. Right now a 128GB model is
within a dollar of its all-time low at just $18.
</item 3>

<item 4>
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
</item 4>

<item 5>
WIRED’s 2023 Prime Day Apple deals included a magnetic, USB-C Mobile Pixels portable monitor with a 13-inch display; a versatile laptop stand for bed or couch
use; the Twelve South StayGo Mini USB-C hub, compatible with iPads and MacBooks; and a lightweight tablet stand featured in WIRED guides. A four-port USB-C
charger offering 100 watts per port was also discounted. The second-generation Apple Watch SE offers health and fitness tracking, an S8 chip, Compass
</item 5>

<item 6>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It clicks right into the bottom of your device, and even comes in fun colors. This model has a 12-watt Lightning connector but there is a 22.5-watt USB-C
version for the iPhone 15 or Android phones for $22 ($10 off). Both connectors fold away when you aren't using them. If you use a particularly thick case, this
may not work. You'll likely be able to charge most phones fully once before needing to recharge the power bank itself via the included USB-C cable.

We are big fans of the Backbone One (8/10, WIRED recommends) and it appears in our Best Mobile Game Controllers guide. It slides open to cradle your phone and
is very responsive, with buttons and bumpers that feel nice and clicky. The USB-C version that is on sale will work with most Android phones and the new iPhone
15 range.

This 2-in-1 charger is featured in our guide to the Best MagSafe Accessories. The price matches the lowest we have tracked.
</item 6>

<item 7>
A 2023 Black Friday Apple-deals roundup highlights a three-in-one charger for iPhone, Apple Watch Series 7/8/9/Ultra, and AirPods, plus Anker’s compact 67W GaN
charger with two USB-C ports and USB-A. A Satechi charger can power two MacBook Pros at once, making it useful for busy desks.
</item 7>

<item 8>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It fluctuates in price very often, but it's still a good deal.

Satechi's fold-up wireless charging stand has a 10,000-mAh capacity (complete with LEDs to show you how much juice you have left) and can wirelessly charge both
your phone and a wireless earbuds case (as long as it's Qi-certified). There's also a USB-C port to power up a third device. The only gripe we have is that it's
slow—delivering 10 watts of wireless charging power for phones (7.5 watts for iPhones), 5 watts for earbuds, and 10 watts via the USB-C port.

Apple 35-Watt Dual USB-C Port Compact Power Adapter Photograph: Apple

Apple's dual USB-C port power adapter is an essential accessory if you have a tendency to forget to pack chargers for your devices on the go. With two USB-C
ports, you can use it to recharge both your iPhone and MacBook simultaneously.
</item 8>

<item 9>
WIRED’s October Prime Day picks include a compact phone-bottom power bank with a 12W Lightning connector (or 22.5W USB-C model for $22, $10 off); thick cases
may prevent use, and it typically charges a phone once. The USB-C Backbone One controller suits most Android phones and iPhone 15s. A featured 2-in-1 charger is
at its tracked low price. A 20,000-mAh power bank offers 65W USB-C PD
</item 9>

<item 10>
The Verge rounded up staff-loved gear still discounted after Black Friday/Cyber Monday, spanning repair tools, travel, home, and pets. Highlights include the
46-piece Tekton electronics repair kit ($22), Anker 321 travel power strip ($15), Sonos Roam speaker ($134), Epicka universal adapter ($20), and ChomChom
reusable pet-hair remover ($25). Staff also praised a ceramic safety cutter, charging station, carry-on backpack, solar string
</item 10>

<item 11>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hands on with the Pixel 8 Pro: Darrell took the newly unveiled Pixel 8 Pro for a whirl, and he liked what he saw. While very similar to last year’s model (the
Pixel 7 Pro), Darrell felt that the improved cameras, brighter screen and enhanced AI-powered features made it enough of an upgrade to (potentially) warrant a
purchase — minus the underutilized temperature sensor. Stay tuned for his full review.

Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board,
calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a
report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
</item 11>

<item 12>
A featured USB-C charger is at its lowest observed price, with two ports: up to 65 W from one port alone, or 45 W and 20 W when both are used; it folds for
portability. The Satechi Duo wireless charger and power bank has a 10,000-mAh capacity, battery-level LEDs, wireless charging for a phone and Qi earbuds, plus
USB-C charging for a third device. A coupon unlocks its full discount at checkout.
</item 12>

<item 13>
The deals include a charger capped at 7.5 W with a detachable USB-C cable and cooling fan; an Anker 5,000-mAh power bank that plugs into a phone, with rotating
USB-C/Lightning connectors (but may not fit thick cases); and a 15-W 2-in-1 wireless charger for iPhone and earbuds. The Anker 737 offers 24,000 mAh,
laptop-level output, a battery-status display, and a one
</item 13>

<item 14>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Older buildings especially suffer from what I can only describe as loose socket syndrome, where those very convenient modern boxy socket extenders with five
different USB and USB-C charging ports simply cannot stay in place and fall right out of the wall because they’re too heavy. After one (totally pleasant)
vacation where I had to charge my phone, watch, AirPods, and laptop in a weird corner of my room with the plug-in charging hub propped up on a strategically
balanced mountain of books and sham pillows, I bought this Anker combination extension cord / power strip. It’s not a full power strip — just a cube with a few
sockets along with USB and USB-C charging ports at the end of a five-foot cable. I’ve brought it on a few trips since then. It takes up extra space in my
suitcase but each time has left me feeling vindicated about the purchase.

The three prongs at the end of the cable are static, rather than folding flat for easy packing.
</item 14>

<item 15>
WIRED’s 2023 Black Friday Apple deals include discounts on iPad accessories, a portable, lightweight tablet stand featured in its accessory and work-from-home
guides, and a compact Hyper dongle with 60-W USB-C, USB-A, MicroSD/SD, audio, and 4K/60-Hz HDMI. A portable monitor is praised as a space-saving second screen,
though it needs adhesive magnets and suits Slack more than color-critical work. Apple Watch Series 9 offers faster performance
</item 15>

<item 16>
The article highlights Apple-accessory deals, including a compact USB-C hub with passthrough charging, USB-A, HDMI, and headphone ports. A MacBook dock supports
up to three displays, six USB 3.0 ports, Gigabit Ethernet, and up to 60-watt charging; it was at its lowest tracked price. Satechi’s 108W charger offers three
USB-C ports and flexible power sharing, while its 165W four-port GaN charger can power two MacBook Pros simultaneously
</item 16>

<item 17>
The deal roundups highlight discounted tech across Black Friday and October Prime Day: Samsung’s 1TB T9 portable SSD is $110; microSD cards start at $11,
including Samsung Pro Plus, Evo Select and Pro Ultimate models; and DJI’s Osmo Action 3 Creator Combo is $319. Other deals include gaming mice and controllers,
SSDs, chargers, headsets, smartwatches, monitors, cameras, laptops and tablets. Picks praised for performance include the MacBook
</item 17>

<item 18>
Black Friday deals include a long USB-C cable for $7.99, delivering up to 100W; a higher-end cable with 40Gbps data transfer and 8K display support is also
discounted. PopSockets accessories are 25% off, including a $22.50 MagSafe grip/stand for iPhone 12 and newer. Four AirTag keychain holders cost $8.91. Peak
Design’s Creator Kit links phones to mounts and includes tripod, GoPro, and
</item 18>

<item 19>
WIRED’s October Prime Day roundup notes Satechi’s foldable 10,000-mAh wireless charging stand is a solid deal, though it has been cheaper. It can charge a Qi
phone and earbuds case simultaneously, plus a third device via USB-C; charging is relatively slow (up to 10 W, or 7.5 W for iPhones). Sony’s WF-1000XM5 earbuds
offer balanced sound, comfortable fit, and active noise cancellation.
</item 19>

<item 20>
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
</item 20>

<item 21>
Engadget’s October 2023 Prime Day headphone roundup highlights Apple AirPods Pro (USB-C) at Amazon for $189, $50 off and a new low; the Lightning version costs
the same. Both offer strong ANC, excellent transparency, warm sound, and Apple features like hands-free Siri, Find My, and fast pairing. Sony LinkBuds S earn an
honorable mention for compact design, decent ANC, useful features, warm sound, and lower price than the WF-1000XM
</item 21>

<item 22>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
It's been an Engadget favorite for a while thanks to its sequential read speeds of 560MB/s and a standard 2.5-inch design that should make it easy to swap in
for your desktop's or laptop's used-up drive.

Other great deals for after Prime Day

Anker 511 Charger

Anker 511 Charger (Nano 3) $20 $23 Save $3 See at Amazon

New Apple Watches don’t come with power adapters, so if you’re looking for one that can deliver a quick charge, we recommend Anker's 511 (Nano 3) charging
brick. It’s down to $20 which is a mild, $4 discount, but still a welcome price for a worthwhile smartwatch accessory.
</item 22>

<item 23>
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
</item 23>

<item 24>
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
</item 24>

<item 25>
Wired’s Nov. 25, 2023 Apple Black Friday deals roundup featured a Satechi four-port hub, still a solid deal despite having dropped to $40 in July. Its removable
aluminum cover reveals an M.2 SATA SSD slot; it also offers two USB-A ports, 100W USB-C pass-through charging, and 4K HDMI. It does not support NVMe M.2 drives.
The article also identifies an OtterBox charger as runner-up in its best
</item 25>

<item 26>
WIRED’s October Prime Day and holiday deal guides cover discounted baby gear, strollers, scooters, mattresses, appliances, kitchen tools, vacuums, air
purifiers, pet products, and smart-home devices, highlighting tested value and key trade-offs. The Verge recommends rice cookers and toaster ovens, including
Zojirushi models. Daye launched a £99 mail-in tampon-based STI test. Teenage Engineering’s $299 K.O. II is an approachable
</item 26>

<item 27>
WIRED’s 2023 deal guides tracked and tested Black Friday/Cyber Monday and Prime Day discounts on Apple devices and accessories, updating offers through November
27. Coverage included iPads, MacBooks (including M3 models), Apple Watches, AirPods/Beats, chargers, cases, keyboards, monitors, hubs, stands and mounts.
Featured picks ranged from the affordable iPad and 5K Studio Display to AirTags, Zagg privacy protectors, Nomad cables and Ot
</item 27>

<item 28>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can also use it to power up
smartphones, tablets, and other gadgets.

for $7.99 ($12 off) at Amazon. The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can
also use it to power up smartphones, tablets, and other gadgets. PopSockets is taking 25 percent off various grips, mounts, cases, and other accessories,
including this PopGrip for MagSafe phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer.

phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer. The worst thing about AirTags is you need something to stick them
in. Here’s a pack of four AirTag keychain holders for $8.91.
</item 28>

<item 29>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
Aesthetics aside, it's also a fairly well-rounded case. The cutouts are all accurate, the buttons are great, and it comes with MagSafe support. We tested this
case with the iPhone 14, but this one is for the iPhone 15 Pro Max.

Photograph: Apple

Apple AirTags are our favorite Bluetooth trackers for iPhone users. This isn't a crazy sale, but getting these in a bundle of four means you can keep track of
every set of keys, your luggage for a trip, or even your kids' backpack all at once.

Those with an iPhone 14 or earlier can never have too many Lightning cables. These cables from Nomad are durable, available in different lengths, and come with
the choice between USB-C and USB-A for the other end.

Retailer Sale Pages
</item 29>

<item 30>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It packs a 1264Wh-capacity battery, loads of ports, three AC outlets, and is rated at 2,000 watts with a 4,000-watt peak power capability, which means you can
plug in electric grills and other small appliances without worrying.

Tile Sticker Two-Pack Photograph: Tile

If you're constantly losing remotes, Tile's Stickers can come in handy. These Bluetooth tracker stickers can be stuck onto remotes, e-readers, or anything else
you want to keep track of within a 150-foot range. This is the best price we've seen since last year.

Petcube makes some of our favorite pet cameras, and this one holds more treats (1.5 pounds) and larger pieces (up to 1 inch in diameter) than some of the others
we tried. The Bites 2 looks good and has an extensive four-microphone array that sounds great both ways.
</item 30>

<item 31>
The 2023 Apple Black Friday roundup highlights wireless chargers and accessories. A 5,000-mAh USB-C power bank includes a short cable but may not work well with
thick phone cases. Belkin’s compact, T-shaped 3-in-1 charger suspends two devices and has a cooling fan. Courant’s linen-wrapped Catch:2 charges two devices,
with status lights and nonslip feet, though phone placement must be precise. A recommended 2-in-1 MagSafe
</item 31>

<item 32>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
One of the company's 67W USB-C chargers is 37 percent off, bringing it to $38 and matching its all-time low. Our top 65W fast wall charger, Anker's 735
GaNPrime, is down to a new low price after a 38 percent discount. And the Anker Nano Power Bank is seeing one of its first discounts since coming on the market
a couple months ago.

Meta Quest 2 VR headset

The Meta Quest 2 VR headset is $50 off and down to $249 at several retailers. That matches the best price we’ve seen. At GameStop and Target, you can get the
device with a $50 gift card. Despite the launch of the impressive Quest 3, we still consider the Quest 2 to be one of the best VR headsets available right now —
precisely because of its more affordable price.
</item 32>

<item 33>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This 2.5-inch cube from Anker is a great compact charger. It comes with a MagSafe pad on top (that charges at up to 15 watts), a top section that hinges to a
60-degree angle to reveal a charging surface for your AirPods, and a shelf on the side that has a built-in Apple Watch charger (which can comfortably
accommodate any Apple Watch including the Ultra). You'll also get a 5-foot cable and a 30-watt charger in the box. It supports fast charging too.

Anker 737 Power Bank Photograph: Anker

We just added this power bank as our top upgrade pick in our guide to the Best Portable Chargers. It's pricey, but today's deal makes it more accessible. It
charges from zero to completely full in an hour and boasts a whopping 24,000-mAh capacity. And it's powerful enough to charge laptops and tablets as well as
phones and other gadgets. There's even a built-in display to monitor stats like temperature and remaining battery percentage.
</item 33>

<item 34>
The 2023 Wired Apple Black Friday guide highlights several charging deals: a compact, reliable hub with two USB-A ports, two USB-C ports, and three AC outlets;
a 24,000-mAh power bank that charges in about an hour and outputs up to 140W; and a foldable Belkin Duo for charging iPhone and Apple Watch together. The
26,800-mAh Zendure SuperTank Pro offers four ports and up to 100W, making it a favorite for
</item 34>

<item 35>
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
</item 35>

<item 36>
A WIRED Black Friday 2023 roundup highlighted a Baseus charger with a stand, four 100-watt USB-C ports, and its lowest tracked price; apply the coupon at
checkout. A Baseus 10,000-mAh power bank was also discounted: it charged an iPhone 14 Pro once plus 64% more, and includes a USB-C cable. Its 6,000-mAh version
was $30 ($20 off). These offers required Amazon Prime. Apple’s dual-port
</item 36>

<item 37>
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
</item 37>

<item 38>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
You can just take it off to wirelessly charge your device.

This cable can do it all, which is why it's currently sitting at the top of our Best USB-C Cables guide. It can deliver 100 watts, transfer data at up to 40
Gbps, and serve an 8K display (or two 4K displays). It supports DisplayPort Alt Mode (DP Alt Mode), USB Power Delivery (USB-PD), and PPS, and it is
backward-compatible with all earlier standards. It's pricey, even with the discount, but it rarely dips this low. This is also the longest size; the shorter one
is also on sale.

The Creator Kit acts as the link between your phone and various mounting solutions. It comes with a magnetic locking mount that works with the Peak Design
SlimLink phone case and a few different mounting options including a Peak Design Arca quick-release plate, a GoPro mount adapter, and a 1/4-inch tripod mount.
</item 38>

<item 39>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
Plug it in via the USB-C port on your laptop and you'll have access to another USB-C port for passthrough charging, a USB-A port, an HDMI output, and a
headphone jack. It's also fairly compact and thin, so it won't add to much bulk to your laptop.

This is the runner-up to the aforementioned Twelve South StayGo Mini in our guide to Best MacBook Accessories. With support for up to three displays at once
(either DisplayPort or HDMI for each), it's an excellent choice for anyone using multiple monitors to get work done. The dock also packs six USB 3.0 ports (two
on the front, four in the back) and a gigabit Ethernet port. All you have to do is plug in your MacBook for a multi-monitor setup instantly. With an output of
up to 60 watts, you can also the dock to charge your laptop as well. This is also the lowest price we've tracked, so far.

We recommend Satechi's 108-watt wall charger if you own a MacBook Pro.
</item 39>

<item 40>
The article highlights Apple-related Prime Day accessories: a 35W dual-USB-C charger can power an iPhone and MacBook together; the compact, foldable MagSafe Duo
charges iPhone, Apple Watch, AirPods, and other Qi devices. iOttie’s Velox Pro is a secure, adjustable magnetic wireless car mount for iPhone 12 and newer,
usable one-handed. ESR’s affordable foldable travel charger props up an iPhone and supports Apple Watch Nightstand mode, but charges slowly
</item 40>

<item 41>
WIRED, Polygon, and Engadget’s 2023 deal coverage tracked Apple/Samsung holiday and Prime Day discounts across Macs, iPads, watches, AirPods, and accessories.
The $4,000 16-inch M3 Max MacBook Pro impressed with power, ports, four-display support, XDR screen, and 26h45 battery; M3 Pro suits creators, M3 offers value,
and M2 Airs suit everyday use. iPad deals included ninth-gen at $
</item 41>

<item 42>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Petersen has spent the past month cutting costs, including laying off about 20% of its workers, or about 600 people.

If Flexport acquires the technology, the company plans to restore Convoy’s trucking services for as many customers and partners as possible, according to WSJ’s
source. And folks, that’s going to cost money. Is Petersen’s reign of financial frugality already over?

Other deals that got my attention …

Faction, the driverless tech developer, raised an undisclosed amount in a round led by TDK Ventures. Ducera Partners, Trucks Venture Capital and Fifty Years
also joined the round.

Ola Electric raised $384.4 million in a funding round, which included about $240 million in debt. Singapore’s sovereign wealth fund Temasek led the funding
round and Indian government-backed lender State Bank of India bankrolled the debt.
</item 42>

<item 43>
WIRED and Polygon’s 2023 deal guides cover chargers, power banks, hubs, cables, wireless stands, car mounts, and Apple accessories. Highlights include
10,000-mAh Satechi wireless chargers, 65–165W USB-C chargers, laptop-capable power banks up to 140W, multi-device MagSafe stations, and hubs with HDMI,
Ethernet, or SSD slots. Charging speeds and compatibility vary; thick cases can interfere. Choose USB-PD watt
</item 43>

<item 44>
SoftBank Corp takes 51% of Cubic Telecom for $513M to drive into the connected car world (TechCrunch, 2023-12-05T07:24:23+00:00)
The bigger gap in the market that the company has been targeting and building to plug for the last several years has been that, while tech companies and
automakers have been working on ways to build more functionality into vehicles — whether that be more clever ways to manage and respond to diagnostics on the
vehicle, or give you an easier way to listen to Spotify, or to help drive a car altogether — the piece that has remained more tricky is the internet
connectivity to make all of that work.

Typically, car makers will have to cut deals with individual carriers region-by-region, which is time-consuming, costly and does nothing for creating a seamless
experience at the front end for users, either. Cubic’s platform acts as a wholesale aggregator, and it essentially helps to manage all of that automatically and
at a lower cost, so that cars come delivered into a market ready to use, and if those cars are then driven into another region, they will continue to work
there, too.
</item 44>

<item 45>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
If you want to stay powered up on your travels, you need a travel adapter, and this one from Epicka is the budget pick in our Best Travel Adapters guide. It
works in more than 150 countries and has four USB-A ports on the bottom, plus a 15-watt USB-C port on the side. It has dropped this low before, but not for a
while.

Get not one, not two, but four of our favorite smart bulbs for the best price we've seen all year. These smart bulbs are easy to use, beautifully vibrant, comes
with a variety of present colors, and work with Amazon Alexa and Google Assistant.

Photograph: Nanoleaf

We love this light kit for adding fun ambient lighting to any room. Each hexagon is its own light, so you can control and customize the hexagons into just about
any design of your choosing—both in color schemes. and onto your wall. Just grab a level to make sure you put them on straight!
</item 45>

<item 46>
Wired’s 2023 Prime Day Apple deals feature sweat-resistant earbuds with excellent sound and nine hours of battery life, plus 18 more hours from the case; some
features require Apple devices. Charger picks include Anker’s compact 3-in-1 Wireless Charging Cube (15W MagSafe, AirPods and Apple Watch charging, bundled
cable and adapter), Anker’s 3-in-1 MagSafe Dock, and Belkin’s compact, favorite 3-in-1 charger
</item 46>

<item 47>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Backbone says the USB-C models will work with Apple’s new iPhone 15 lineup as well.

Crucial MX500

The Crucial MX500 internal drive is on sale for $46 right now. It's been an Engadget favorite for a while thanks to its sequential read speeds of 560MB/s and a
standard 2.5-inch design that should make it easy to swap in for your desktop's or laptop's used-up drive.

Your October Prime Day Shopping Guide: See all of our Prime Day coverage. Shop the best Prime Day deals on Yahoo Life. Follow Engadget for Prime Day tech deals.
Learn about Prime Day trends on In The Know. Hear from Autoblog’s experts on the best Fall Prime Day deals for your car, garage, and home, and find Prime Day
sales to shop on AOL, handpicked just for you.
</item 47>

<item 48>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
It has a little stand to prop it up, a short cord that goes out to an outlet, and four USB-C ports that output 100 watts each. This is the lowest price we've
tracked.

Click the coupon button to see the discount at checkout. We recommend this Baseus charger if you're looking for a high-capacity option. With a 10,000-mAh
capacity, WIRED contributor Simon Hill says it charged his iPhone 14 Pro once and then delivered an additional 64 percent the second time before tapping out. It
comes with a USB-C cable too. The 6,000-mAh version is also on sale for $30 ($20 off). These deals are only applicable to Amazon Prime members.

Apple 35-Watt Dual USB-C Port Power Adapter Photograph: Apple

If you tend to forget to pack chargers for your devices, Apple's dual USB-C port power adapter is an essential accessory.
</item 48>

<item 49>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
There's even a built-in display to monitor stats like temperature and remaining battery percentage.

This heavy metal brick is a good option for charging laptops and smaller gadgets. It packs 20,000 mAh and supports a wide variety of fast charging standards.
There is one USB-C PD port rated at 65 watts, two USB-A QC ports at 30 watts apiece, and a micro-USB input (though you are best using the USB-C to recharge it).
We haven't seen it go on sale very often.

This travel kit from ESR works well if you want something that can prop your iPhone in portrait or landscape orientation. It can also display your Apple Watch
in Nightstand mode, so you can peek and see how long before you must get out of bed. The main body folds open with a MagSafe charging pad for your iPhone and a
slot behind for your AirPods. We have seen this dip a little lower, but this is still a solid deal.
</item 49>

<item 50>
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
</item 50>
=== END ITEM id=8a126f1d0ab2f509 ===

=== ITEM id=0138bd0c12820c99 ===
Gold sentences and facts:
Sentence 0: In blog posts and press materials, Google touted Gemini’s superior architecture and capabilities, claiming that the model meets or exceeds the performance of other leading gen AI models like OpenAI’s GPT-4.
  Fact 0.0: Google touted Gemini's superior architecture in blog posts and press materials.
  Fact 0.1: Google touted Gemini's superior capabilities in blog posts and press materials.
  Fact 0.2: Google claimed Gemini meets or exceeds the performance of other leading gen AI models.
  Fact 0.3: Google claimed Gemini meets or exceeds the performance of OpenAI's GPT-4.
Sentence 1: But while this will probably come up later in the trial, Epic chose to focus more on simply painting Google as the bad guy on day one.
  Fact 1.0: This will probably come up later in the trial.
  Fact 1.1: Epic chose to focus more on simply painting Google as the bad guy on day one.
Sentence 2: It will attempt to argue that Google restrains competition within two separate markets, including the distribution of apps to Android users and the market for payment processing solutions for content inside Android apps.
  Fact 2.0: Epic will attempt to argue that Google restrains competition within two separate markets.
  Fact 2.1: One of the two markets is the distribution of apps to Android users.
  Fact 2.2: The other market is the market for payment processing solutions for content inside Android apps.
Sentence 3: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 3.0: Helena World Chronicle, an Arkansas-based publisher, filed the case.
  Fact 3.1: The case argues that Google 'siphons off' news publishers' content, readers and ad revenue.
  Fact 3.2: The case argues this is done through anticompetitive means.

Retrieved items:
<item 1>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
The competitive landscape with other app stores, OEMs

The tech giant additionally plans to push back at Epic’s claims that it doesn’t have competition in the app store business. It will point out that not only does
the Play Store compete with Apple’s App Store, which the Ninth Circuit ruling in the Apple case agreed upon, too, but Android also supports competitive app
stores like Samsung’s Galaxy Store and Amazon’s Appstore.

Epic, however, will attempt to demonstrate that Google makes it hard for alternative app stores to succeed and reach consumers, noting that 90% of apps are
still downloaded through Google Play. And it will point out that Google bundles the Play Store with other Google apps that Android OEMs (original equipment
manufacturers) have to agree to in order to use Android.

Epic will also bring up “Anti-Fragmentation Agreements” (AFAs) that prevent the OEMs from modifying Android to allow for frictionless downloading of apps
outside of Google Play.
</item 1>

<item 2>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
“Android’s choice and flexibility work well for consumers and developers of all sizes. We look forward to making our case in court as we fight to keep our users
safe from harm, partner with developers to grow their businesses, and keep the Android ecosystem thriving and healthy for everyone,” reads a Google blog post by
Wilson White, VP, Government Affairs & Public Policy.

Epic’s lawsuit originally involved Match and several U.S. attorneys general, but Google reached a settlement with the latter last month and with Match last
week. Epic will now fight the antitrust battle on its own. The lawsuit, held in the U.S. District Court in California’s Northern District, will include
testimony from a number of Google and Android execs, including CEO Sundar Pichai, and Epic Games CEO Tim Sweeney, as well as Apple, Netflix and other Android
developers.

Google is also involved in another antitrust lawsuit with the Department of Justice over its alleged search monopoly.
</item 2>

<item 3>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
SGE, it argues, offers web searchers a way to seek information in a conversational mode, but ultimately keeps users in Google’s “walled garden” as it
“plagiarizes” their content. Publishers also can’t block SGE because it uses the same web crawler as Google’s general search service, GoogleBot.

Plus, it says Google’s Bard AI was trained on a dataset that included “news, magazine and digital publications,” citing both a 2023 report from the News Media
Alliance and a Washington Post article about AI training data for reference. (The Post, which worked with researchers at the Allen Institute for AI, had found
that News and Media sites were the third largest category of AI training data.)

The case points to other concerns, too, like changing AdSense rates and evidence of improper spoliation of evidence on Google’s part, by its destruction of chat
messages — an issue raised in the recent Epic Games lawsuit against Google over app store antitrust issues, which Epic won.
</item 3>

<item 4>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
The case also arrives alongside the filing of the U.S. Justice Department’s lawsuit against Google for monopolizing digital ad technologies, and references the
2020 Justice Department’s civil antitrust suit over search and search advertising (which are different markets from digital ad technologies in the more recent
suit).

“The anticompetitive effects of Google’s scheme cause profound harm to competition, to consumers, to labor, and to a democratic free press,” reads an
announcement posted to the website of the law firm handling the case, Hausfeld.

“Plaintiff Helena World Chronicle, LLC invokes the Sherman Act and Clayton Act to seek class-wide monetary and injunctive relief to restore and ensure
competition for digital news and reference publishing and set up guardrails to preserve a free marketplace of ideas in the new era of artificial intelligence,”
it states.

A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless.
</item 4>

<item 5>
Tim Sweeney on Epic’s victory royale over Google (The Verge, 2023-12-12T19:17:14+00:00)
We established a market worldwide, excluding China. So any remedies, we would presume, would be worldwide. We also have the European DMA; we have Epic v. Apple
and Epic v. Google cases coming up in Australia, and another one in the UK.

It’s not just Epic anymore, there’s a lot of legislators, there’s a lot of regulators, and there’s other litigation all pushing in the direction of openness.
And we’re going to do absolutely everything we can.

Do you have anything to say to your former partners in litigation, Match Group, that abandoned you at the last minute and may now be regretting it?

Oh, yeah, no. Match has been an awesome partner and a fellow member of the Coalition for App Fairness. I really hope that they got out of their settlement what
they needed to get for their business. Very few companies have the resources that Epic has to fight multinational litigation against the world’s two most
powerful companies.
</item 5>

<item 6>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
Didn’t other parties sue Google too?

They did! And then, they all settled. All 50 state attorneys general and a number of consumers have tentatively settled with Google over app store antitrust
claims, though it’s not clear what the deal might include.

Match Group, the company behind Tinder, Match.com, OkCupid and other dating apps, just reached a surprise last-minute settlement too, one that makes it sound
like Match effectively gave up.

Epic stands alone.

Could we get a settlement between Google and Epic as well?

Epic seems to have no interest in settling as long as the “Google tax” exists, and the company’s repeatedly said it’s not interested in cash. So far, the
company’s been willing to push these cases all the way through multiple appeals, cost be damned.

It’s not clear what Google could proactively offer that would satisfy Epic, since CEO Tim Sweeney has also publicly suggested that Google would simply
circumvent any settlement it offers.
</item 6>

<item 7>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
As an example, Epic will point to Activision Blizzard, the owner of King.com and maker of Candy Crush and Call of Duty, as one developer that wanted to go the
route of opening its own app store. Google and Activision Blizzard then entered into a three-year agreement in January 2020, worth approximately $360 million,
to keep the developer on Google Play, Epic will argue.

Google, however, will characterize this program as a way to incentivize developers to launch their apps on Android at the same time as they launch on iOS and
plans to dispute Epic’s claims that it prevented developers from opening their own app stores.

Android allows sideloading

Google will make note that, unlike Apple, it also allows apps to be sideloaded on Android devices — something Epic takes advantage of today. It will note this
process is streamlined and helps keep users safe.
</item 7>

<item 8>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
law. The Google outcome could also have a ripple effect on other Big Tech cases. The FTC sued Amazon in September for using anticompetitive and unfair
strategies to illegally maintain its monopoly power. The DOJ has been investigating Apple for years over the company’s policy for third-party apps on its
devices and whether it unfairly favors its own products. There’s an ongoing case between the FTC and Facebook, wherein the agency calls on Facebook to sell
Instagram and WhatsApp.

This isn’t Google’s only antitrust case in trial right now. The search engine giant last week settled a separate antitrust lawsuit with dating site Match Group.
On November 6, Google went to trial with Fortnite maker Epic Games. The latter hopes to prove that Google engages in anticompetitive behavior with regard to its
Android app store, Google Play, and its commission structure.

Now, onto the roundup!
</item 8>

<item 9>
The Epic v. Google trial may come down to simple v. complicated (The Verge, 2023-11-07T15:00:40+00:00)
The future of Google’s app store is at stake in a lawsuit by Fortnite publisher Epic Games. Epic sued Google in 2020 after a fight over in-app purchase fees,
claiming the Android operating system’s Google Play Store constituted an unlawful monopoly — while Google says its demands would damage Android’s ability to
offer a secure user experience and compete with Apple’s iOS. Follow along with updates here.

Bornstein showed jurors charts of Google’s fat app profit margins (70 percent on $12 billion in revenue a year, says Epic) and pointed out several ugly-seeming
ways Google has allegedly attempted to keep anyone from taking that money away — like paying game developers not to build their own app stores or standalone app
launchers like Epic did with Fortnite.

“Google pays actual and potential competitors not to compete. Literally gives them money and other things of value,” said Bornstein. “It’s like Google saying,
‘Here’s $360 million’ — that’s an actual number you’ll hear about — why don’t you sit this one out and let me win?”
</item 9>

<item 10>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
Match may have settled its antitrust lawsuit with Google last week, but Fortnite maker Epic Games is still set to go to trial with the tech giant today,
November 6, in hopes of convincing a jury that Google engages in anticompetitive behavior with regard to its Android app store, Google Play, and its commission
structure. This case will differ slightly from Epic’s battle with Apple on the same topic because, this time, Epic can’t allege there’s no other way to load
apps onto Android devices, as it could with Apple, because Android does allow for sideloading apps. Though Epic will suggest Google makes that process
cumbersome, the bulk of its arguments will center around what it believes are anticompetitive agreements between Google and device manufacturers and developers.

The precedent Epic’s case will rely on is a Microsoft case where courts found Microsoft to have a monopoly over the operating system and were abusing it, making
it hard for users to download alternative browsers, like Netscape, on Windows devices.
</item 10>

<item 11>
A federal jury found Google illegally monopolized Android app distribution and payments, siding with Epic after a four-week trial. CEO Tim Sweeney called the
verdict a landmark for developers, citing evidence Google paid developers, carriers, and device makers to deter rival stores, while granting Spotify unusually
favorable fees. He said Epic rejected special deals and seeks open competition for everyone. Epic plans to pursue worldwide remedies and expand its store beyond
games; Google will appeal. Sweeney contrasted Google’s documented conduct with Apple’s more
</item 11>

<item 12>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A new class action lawsuit filed this week in the U.S. District Court in D.C. accuses Google and parent company Alphabet of anticompetitive behavior in
violation of U.S. antitrust law, the Sherman Act, and others, on behalf of news publishers. The case, filed by Arkansas-based publisher Helena World Chronicle,
argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means. It also specifically cites new AI
technologies like Google’s Search Generative Experience (SGE) and Bard AI chatbot as worsening the problem.

In the complaint, Helena World Chronicle, which owns and publishes two weekly newspapers in Arkansas, argues that Google is “starving the free press” by sharing
publishers’ content on Google, losing them “billions of dollars.”

In addition to new AI technologies, the suit points to Google’s older question-and-answer technologies, like the “Knowledge Graph” launched in May 2012, as part
of the problem.
</item 12>

<item 13>
The Epic v. Google trial may come down to simple v. complicated (The Verge, 2023-11-07T15:00:40+00:00)
The upshot for consumers, Epic’s earlier legal filings have suggested, is that we pay higher prices for apps than we would if there were more competition and /
or lower app store and payment processing fees. But while this will probably come up later in the trial, Epic chose to focus more on simply painting Google as
the bad guy on day one.

It’s not clear how much of that evidence will hold up on closer examination. That $360 million, for instance, refers to an alleged payment that kept Activision
from opening an app store that could compete with Google Play. But Activision told The Verge in 2022 that it “never entered into an agreement that Activision
would not open its own app store” — and Google is now, it says, armed with the evidence to prove it. On Monday, Epic’s attorney admitted Google “was too clever”
to draw up contracts that specifically forced developers not to compete with the Play Store. The overall narrative is compelling, though — and I’m not sure
Google’s opening statement countered it.
</item 13>

<item 14>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
But if you do want to see a vision of a future that Epic would accept, look no further than this letter it sent to state attorneys general — laying out a
settlement that would basically prohibit Google from doing the anticompetitive things that Epic claims it did.

There’s also this tweet from Sweeney:

Google wouldn’t tell The Verge if it’s offered Epic any kind of settlement yet.

Why if I just want the dirty laundry on both these companies? You promised dirt...

Oh, it could get good.

The allegations made before trial suggest Google was playing loads of dirty tricks with names like “Project Hug,” “Project Agave,” and “Project Banyan”, with
Epic claiming it’s seen evidence Google was paying off game developers and phone makers not to abandon its app store — to the tune of hundreds of millions of
dollars. Google allegedly even toyed with the idea of buying Epic to keep Fortnite from inspiring other game developers to abandon ship.

Plus, there’s evidence Google deleted potentially incriminating messages to keep them out of a court’s hands.
</item 14>

<item 15>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
Google will say that every Samsung Galaxy phone has “a competing app store right there on the homescreen,” even though Google apparently tried to quash that
store, too, fearing it could cost the company billions.

We caught Google trying to play the China card in a pre-briefing with press, reminding us that Epic is 40 percent owned by Chinese company Tencent — even though
Google itself allegedly considered teaming up with Tencent to eliminate the Epic threat. While the parties can’t argue it in court, Google can attempt to subtly
play the China card: “Google may ask a witness once about Tencent’s domicile,” reads one of Judge Donato’s orders.

In the same press briefing, Google suggested to journalists that Epic should have joined the company’s “User Choice Billing” program if it wanted an alternative
payment system, instead of suing. But that program didn’t exist until 2022, long after the lawsuit, and it only knocks 4 percentage points off Google’s fee.

When should we expect a jury verdict?
</item 15>

<item 16>
Epic’s 2020 lawsuit alleges Google monopolizes Android app distribution and payments, suppresses rival stores, and charges developers fees that raise consumer
prices. In opening arguments, Epic portrayed Google as a bullying gatekeeper, citing high Play Store profits, alleged payments to deter competition, and deleted
chats. Google argued Android competes with Apple, permits sideloading and rival stores, and offers security and convenience. The jury must weigh these competing
stories, Epic’s deliberate rule-breaking, and evidence that may
</item 16>

<item 17>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
To make its case, Epic plans to bring claims under Sections 1 and 2 of U.S. antitrust law, the Sherman Act, as well as California’s anticompetitive laws, the
Cartwright Act, and the Unfair Competition Law. It will attempt to argue that Google restrains competition within two separate markets, including the
distribution of apps to Android users and the market for payment processing solutions for content inside Android apps.

Google argues its commissions aren’t just tied to billing, but offers discount for third-party billing options

Today, Google requires apps to use its own first-party billing system, and charges app developers a 15% to 30% commission on the sales it processes.

However, Google will counter Epic’s arguments by pointing out that it has rolled out a new option for app developers called User Choice Billing, which Epic has
declined to use.
</item 17>

<item 18>
Epic Games’ antitrust trial against Google began Nov. 6, 2023, after Google settled with Match and U.S. states. Epic alleges Google’s Play Store commissions and
agreements with device makers and developers suppress rival app stores and payment services, citing sideloading barriers, Android restrictions, and deals such
as Project Hug. Google says Android permits sideloading, competes with Apple and other stores, and offers developers billing discounts; it argues its policies
support security and innovation.
</item 18>

<item 19>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
It will note this process is streamlined and helps keep users safe. But Epic will claim that this process is made to be overly difficult for end users, with
multiple steps involved and “scare screens” that warn users of the security risks involved with sideloading.

Epic will also suggest that Google hid items from discovery by allowing execs and employees to have “off the record” chats, but Google will counter this as
well, saying it has provided the court with thousands of chat logs and millions of documents.

The tech giant will ultimately push the notion that this case isn’t about competition, but about money — that is, Epic Games wants to reach the Play Store’s 2.5
billion users without having to pay.

“Android’s choice and flexibility work well for consumers and developers of all sizes.
</item 19>

<item 20>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
Epic Games will specifically reference one agreement it had made with the OEM OnePlus, to make Epic games available on its devices through the Epic Games app.
But OnePlus had to cancel the deal over concerns that the arrangement would have it bypassing the Google Play Store. The case will also examine a deal between
Google and Samsung that Epic says was designed to prevent the Galaxy Store from being a competitive threat and require Google Play Billing on apps distributed
by Samsung.

Epic will argue Google’s developer agreements are anti-competitive

A second set of agreements Epic will highlight are those between Google and Android app developers themselves. One such program, the “Project Hug” initiative, a
part of the Google Games Velocity Program, will be cited as an example of where Google paid competitors not to distribute their apps on Android outside of the
Play Store by targeting those that were most at risk of attrition from Play, then approaching them with a monetary offer.
</item 20>
=== END ITEM id=0138bd0c12820c99 ===
