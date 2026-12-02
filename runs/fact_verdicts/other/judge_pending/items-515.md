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

This file has 5 items.

=== ITEM id=531d49ce922e01a5 ===
Gold sentences and facts:
Sentence 0: Nintendo claims that the design of the Pro Controller is an `` enhanced version '' of the Classic Controller and `` offers a richer experience '' . Certain games with flexible control schemes , such as Call of Duty : Black Ops II and Trine 2 : Director 's Cut , are also compatible with the Classic Controller . The Wii U Pro Controller is not compatible with previous - generation Wii games .
  Fact 0.0: Nintendo claims that the design of the Wii U Pro Controller is an enhanced version of the Classic Controller.
  Fact 0.1: Nintendo claims that the Wii U Pro Controller offers a richer experience.
  Fact 0.2: Certain games with flexible control schemes are compatible with the Classic Controller.
  Fact 0.3: Call of Duty: Black Ops II is a game with a flexible control scheme that is compatible with the Classic Controller.
  Fact 0.4: Trine 2: Director's Cut is a game with a flexible control scheme that is compatible with the Classic Controller.
  Fact 0.5: The Wii U Pro Controller is not compatible with previous-generation Wii games.
Sentence 1: The Wii U Pro Controller ( Wii U PRO コントローラー ) is a video game controller produced by Nintendo for the Wii U video game console .
  Fact 1.0: The Wii U Pro Controller is a video game controller.
  Fact 1.1: The Wii U Pro Controller is produced by Nintendo.
  Fact 1.2: The Wii U Pro Controller is made for the Wii U video game console.
Sentence 2: The controller functions as a secondary controller released for the console , available separately . The Wii U system can be connected to up to four Wii U Pro Controllers at one time , however Super Smash Bros. for Wii U allows the usage of more than 4 . Like more traditional controllers , it features standard analog sticks and face buttons . Like the Wii U GamePad and Classic Controller Pro and unlike other eighth generation controllers ( i.e. , the DualShock 4 and the Xbox One Controller ) , the triggers are digital ( i.e. , not analog ) .
  Fact 2.0: The Wii U Pro Controller functions as a secondary controller for the Wii U.
  Fact 2.1: The Wii U Pro Controller was released for the console.
  Fact 2.2: The Wii U Pro Controller is available separately.
  Fact 2.3: The Wii U console can be connected to up to four Wii U Pro Controllers at one time.
  Fact 2.4: Super Smash Bros. for Wii U allows the use of more than four controllers.
  Fact 2.5: The Wii U Pro Controller has standard analog sticks.
  Fact 2.6: The Wii U Pro Controller has face buttons, like more traditional controllers.
  Fact 2.7: The Wii U Pro Controller has digital triggers, not analog triggers.
  Fact 2.8: The Wii U GamePad has digital triggers.
  Fact 2.9: The Classic Controller Pro has digital triggers.
  Fact 2.10: Unlike the DualShock 4 and the Xbox One Controller, the Wii U Pro Controller has digital triggers.

Retrieved items:
<item 1>
History of Nintendo
Microsoft settled with Anasacape , while Nintendo went to trial , initially losing and being ordered to pay US $ 21 million in damages . Nintendo appealed , and
on April 23 , 2010 the Federal Circuit reversed the ruling . In November 2010 , Anascape 's appeal to the Supreme Court of the United States was denied . In
mid-September 2006 , during press conferences held in Tokyo , New York , and London on 13 , 14 and 15 September , respectively , Nintendo announced launch
details for its Wii console , as well as demonstrated features of the `` Wii Menu '' GUI . The system was first released on November 19 , 2006 in the US ,
followed by the Japanese launch on December 2 , the Australian launch on December 6 , and the European launch on December 8 . The console sold fast and was a
big breakthrough for Nintendo , picking up the pace lost from their last console , the GameCube .
</item 1>

<item 2>
The European Commission fined Nintendo €149 million for price-fixing dating to the early 1990s. Nintendo launched the dual-screen, touch-enabled DS in 2004,
following a major Anascape patent dispute that was ultimately overturned on appeal. The Wii, released in 2006, became a major success after the GameCube.
Nintendo released the glasses-free 3D 3DS in 2011 and announced the Wii U, its first console supporting 1080p HD.
</item 2>

<item 3>
Nintendo’s Wii U Pro Controller, released separately on November 18, 2012, was designed to appeal to players who preferred a traditional controller. It
resembles the Xbox 360 controller and has two analog sticks, a digital D-pad, face buttons, digital shoulder buttons and triggers, and Bluetooth connectivity. A
1300mAh rechargeable battery provides up to 80 hours of play. A Wii U can connect up to four controllers, though *Super Smash Bros. for Wii U* supports more
</item 3>

<item 4>
The Wii U Pro Controller does not work with previous-generation Wii games. Contemporary coverage discussed its familiar design, Nintendo’s defense of that
design, and reports of an approximately 80-hour battery life; one source said it shared a battery with the 3DS. References also covered syncing Wii Remotes with
a Wii U.
</item 4>

<item 5>
History of Nintendo
The success of the Wii has been attributed to the intended market of the product ; while at the time most competitors were focusing on more adult and fan -
based games , Nintendo decided to release a console for a larger demographic , one including casual gamers , children and those who would n't ordinarily play
video games . Since no other major gaming console was marketing for this image , these other companies were caught mostly unprepared by the success of the Wii
system , and it was n't until 2010 that Sony and Microsoft released consoles targeting the same demographic as the Wii . On September 17 , 2007 , Nintendo of
America closed its official forums , the NSider Forums , indefinitely due to a major overhaul of their site . For months prior , cutbacks in Nintendo of America
's online department led to the trimming back of NSider 's chat hours and the replacement of their annual Camp Hyrule event -- held during August -- with a
sweepstakes . In the meantime , Nintendo encouraged fans to run their own forums . Nintendo - Europe 's forum section of their site was also officially closed
down a week later due to a site revamp , however it had been offline citing `` security issues '' since June of that year .
</item 5>

<item 6>
Wii U Pro Controller
Features ( edit ) See also : List of Wii U games that use the Wii U Pro Controller The controller functions as a secondary controller released for the console ,
available separately . The Wii U system can be connected to up to four Wii U Pro Controllers at one time , however Super Smash Bros. for Wii U allows the usage
of more than 4 . Like more traditional controllers , it features standard analog sticks and face buttons . Like the Wii U GamePad and Classic Controller Pro and
unlike other eighth generation controllers ( i.e. , the DualShock 4 and the Xbox One Controller ) , the triggers are digital ( i.e. , not analog ) . The Wii U
Pro Controller uses the same 1300mAh CTR - 003 battery found in the Nintendo 3DS and 2DS , which can last up to 80 hours before needing to be recharged .
Nintendo claims that the design of the Pro Controller is an `` enhanced version '' of the Classic Controller and `` offers a richer experience '' . Certain
games with flexible control schemes , such as Call of Duty : Black Ops II and Trine 2 : Director 's Cut , are also compatible with the Classic Controller .
</item 6>

<item 7>
Wii U Pro Controller
nintendolife.com . October 3 , 2013 . Retrieved August 16 , 2014 . Jump up ^ `` Wii U Pro Controller Boasts 80 - Hour Battery Life - IGN '' . Uk.ign.com .
October 16 , 2012 . Retrieved September 21 , 2013 . Jump up ^ Liebl , Matt ( June 12 , 2012 ) . `` Nintendo defends Wii U Pro Controller design '' . GameZone .
Retrieved July 28 , 2012 . Jump up ^ `` Wii U Pro Controller Not Compatible With Wii Games '' . Tomshardware.com . Retrieved November 26 , 2012 .
</item 7>

<item 8>
History of Nintendo
System PlayChoice - 10 Super Famicom Box Nintendo Super System Peripherals Add - ons 3D System Data Recorder Disk System Satellaview Super NES CD - ROM (
unreleased ) Super Game Boy Game Boy Camera Game Boy Printer 64DD Rumble Pak e-Reader Game Boy Player Connectivity NES Four Score NES Satellite Game Link Cable
GCN - GBA Link Cable Controllers Family BASIC NES Advantage NES Zapper Power Pad R.O.B. Speedboard SNES Mouse Super Scope Nintendo 64 controller GameCube
controller WaveBird Wireless Wii Balance Board Wii Remote Classic Controller MotionPlus Wii Zapper Third - party accessories Wii Speak Wii U GamePad Wii U Pro
Controller Joy - Con Networking Family Computer Network System Teleplay Modem XBAND Satellaview Nintendo Wi - Fi USB Connector Other Nintendo Power Nintendo DS
& DSi Browser Amiibo Technology Media NES Game Pak SNES Game Pak N64 Game Pak Game Boy Advance Video Nintendo optical discs Nintendo game card Processors 2A03
PPU 5A22 S - APU GSU RCP Gekko Broadway Hollywood PICA200 Espresso Erista List of products Nintendo franchises Mario Super Mario Mario Kart Mario Party Dr.
</item 8>

<item 9>
History of Nintendo
It was launched in Japan on March 2 , 2006 , and three months later in North America and Europe on June 11 and June 23 , 2006 , respectively . On May 25 , 2006
, Reggie Fils - Aimé was promoted to President and COO of Nintendo of America , Inc . The former President , Tatsumi Kimishima , was promoted to Chairman of the
Board and CEO . On July 7 , 2006 , Nintendo officially established a South Korean subsidiary , Nintendo Korea , in the country 's capital , Seoul , which
replaced Daewon Media as the official distributor of Nintendo products in South Korea . Original Wii console with Wii Remote In early August 2006 , it was
revealed that Nintendo , along with Microsoft , was made the target of a patent - infringement lawsuit . Leveled by the Anascape Ltd. , the suit claimed that
Nintendo 's use of analog technology in their game controllers constitutes a violation of their patents . The lawsuit sought to recover damages from both
corporations and possibly force them to stop selling controllers with the violating technology .
</item 9>

<item 10>
The excerpt is a 2018 Wikipedia page footer and navigation list for the Wii U Pro Controller. It links to Wii U hardware, accessories, online services,
software, games, backward compatibility, and supported development tools and engines. It identifies Wii as the predecessor and Nintendo Switch as the follow-up.
The page was last edited April 23, 2018, and is available under a Creative Commons Attribution-ShareAlike license.
</item 10>

<item 11>
History of Nintendo
Law360.com . Retrieved 17 December 2014 . Jump up ^ `` Wii European launch details announced '' . GamesIndustry.biz. 15 September 2006 . Retrieved 18 December
2014 . Jump up ^ Internet Archive Wayback Machine Jump up ^ Gaudiosi , John ( 25 April 2007 ) . `` The untold story of how the Wii beat the Xbox , PlayStation
'' . CNN.com . Retrieved 18 December 2014 . Jump up ^ Stan Schroeder , Mashable ( 25 April 2011 ) . `` Nintendo confirms Wii successor for 2012 '' . CNN.com .
Retrieved 2012 - 10 - 31 . Jump up ^ `` Wii U confirmed for Europe this year '' . Metro . Jump up ^ `` WiiU Price and Release Date Announced '' . WiiU News .
2012 - 09 - 13 . Retrieved 2012 - 09 - 13 . Jump up ^ `` Nintendo Network @ E3 2011 - Introducing Wii U '' . Web.archive.org. 2011 - 06 - 15 .
</item 11>

<item 12>
History of Nintendo
Nintendo 3DS , Wii U , and Nintendo Switch ( edit ) Main articles : Nintendo 3DS , Nintendo 3DS XL , Nintendo 2DS , New Nintendo 3DS , Wii U , and Nintendo
Switch The Wii U console with Wii U GamePad On February 26 , 2011 , the Nintendo 3DS was released in Japan . It was released on March 25 and 27 to Europe and
the US , respectively . The 3DS was part of a large wave of 3D technologies being released at the time ; unlike most of these , the 3DS did not use 3D glasses
for its 3D effect , and instead used parallax barrier autostereoscopy . On April 25 , 2011 , Nintendo confirmed that they were making a new console to be
released in 2012 . On June 7 , 2011 , the console was announced as being named the Wii U . The Wii U is Nintendo 's first console to be able to play video games
in 1080p HD .
</item 12>

<item 13>
The references cover Nintendo’s Wii era: European launch details in 2006, an account of how the Wii outperformed Xbox and PlayStation, and the 2011 announcement
of its successor, Wii U. They also document Wii U’s 2011 E3 introduction and 2012 European launch and pricing announcements.
</item 13>

<item 14>
Wii U Pro Controller
wikipedia.org/w/index.php?title=Wii_U_Pro_Controller&oldid=837880962 '' Categories : Nintendo controllers Wii U Hidden categories : Pages using deprecated image
syntax Articles containing Japanese - language text Talk About Wikipedia Deutsch Español Italiano Português Edit links This page was last edited on 23 April
2018 , at 16 : 07 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree
to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 14>

<item 15>
Wii U Pro Controller
Wii U Pro Controller - wikipedia Wii U Pro Controller Jump to : navigation , search Wii U Pro Controller Wii U Pro Controller Manufacturer Nintendo Type Video
game controller Generation Eighth generation Retail availability November 18 , 2012 Input 2 × analog sticks Digital d - pad 10 × digital face buttons ( two
buttons found under analog sticks ; controller features additional button for syncing purposes ) 2 × digital shoulder buttons 2 × digital triggers Connectivity
Bluetooth Power 1300 mAh , Mini USB B connector ( recharge ) Predecessor Wii Remote ( Plus ) and Classic Controller ( Pro ) Successor Nintendo Switch Pro
Controller The Wii U Pro Controller ( Wii U PRO コントローラー ) is a video game controller produced by Nintendo for the Wii U video game console . History ( edit )
Nintendo unveiled the Wii U Pro Controller at E3 2012 ; the controller is aimed towards attracting `` hardcore '' players to the platform with a more
traditional design , to make the Wii U more competitive with Sony 's and Microsoft 's offerings . Many video game journalists have noted the similarity between
the controller and Microsoft 's Xbox 360 Controller .
</item 15>

<item 16>
Nintendo’s Wii U, a new console rather than merely a Wii controller, launched in 2012 with a touchscreen-equipped controller featuring motion sensors, camera,
NFC, and microphone. After Nintendo president Satoru Iwata died in 2015, Shigeru Miyamoto and Genyo Takeda led temporarily until Tatsumi Kimishima succeeded
him. Nintendo revealed the hybrid, portable-focused Switch in 2016 and released it in March 2017. Its acclaimed launch-year games
</item 16>

<item 17>
Wii U Pro Controller
The Wii U Pro Controller is not compatible with previous - generation Wii games . References ( edit ) Jump up ^ Franich , Darren ( June 3 , 2012 ) . `` The Wii
U Pro Controller looks very familiar ... '' EW.com . Retrieved July 28 , 2012 . Jump up ^ Kain , Erik ( June 5 , 2012 ) . `` Nintendo 's Smart Decision With Its
Wii U Pro Controller '' . Forbes . Retrieved July 28 , 2012 . Jump up ^ Grubb , Jeffrey ( June 3 , 2012 ) . `` Nintendo 's Wii U Pro Controller may make
Microsoft blush '' . VentureBeat . Retrieved July 28 , 2012 . Jump up ^ How to Sync a Wii Remote with a Wii U Console Jump up ^ `` Wii U Pro Controller and 3DS
share the same battery '' . gonintendo.com . November 9 , 2012 . Retrieved August 16 , 2014 . Jump up ^ `` We Opened Up The Nintendo 2DS And Found A 1300mAh
Battery Inside '' .
</item 17>

<item 18>
Wii U Pro Controller
Tomshardware.com . Retrieved November 26 , 2012 . Wii U Hardware Wii U GamePad Off - TV Play Wii U Pro Controller Wii accessories Wii Remote ( Plus ) MotionPlus
Nunchuk Classic Controller Balance Board Wii Speak Third - party accessories Amiibo Online service Nintendo Network Miiverse Nintendo eShop Nintendo TVii Amazon
Instant Video / LoveFilm Hulu Plus Netflix TiVo SpotPass System software Home Menu Amazon Instant Video LoveFilm Crunchyroll Hulu Napster Netflix Niconico Mii
Maker YouTube Wii Mode Wii U Chat Games List Best - selling Balance Board Pro Controller Miis Nintendo Network Wii MotionPlus Virtual Console Japan North
America PAL region Backward compatibility Wii games Wi - Fi Connection Wii applications WiiWare games North America PAL region Wii Mode Virtual Console Japan
North America PAL region Wii series Street U Fit U Party U Sports Club Miscellaneous List of Wii games on Wii U eShop Licensed toolkits Integrated Nintendo Web
Framework Unity Supported Autodesk Gameware CryEngine ( 4th generation ) Havok Gamebryo Umbra Unreal Engine 3 ← Predecessor : Wii Follow - up : Nintendo Switch
→ Retrieved from `` https://en.wikipedia.org/w/index.
</item 18>

<item 19>
History of Nintendo
During the Electronics Entertainment Expo in 2011 , Nintendo 's press conference put a great amount of stress on the abilities and innovations of the new
controller , a unit resembling a tablet . Many gamers were confused after the press conference about whether the Wii U is an entirely new system or just a new
controller for the Wii . The Wii U was , however , a whole new home console system developed by Nintendo . The system was released on November 18 , 2012 in
North America , November 30 , 2012 in Europe and Australia , and on December 8 , 2012 in Japan . It featured a new controller with a 6.2 inch touchscreen , two
thumb pads , four shoulder buttons , a directional pad , and four lettered buttons . It also featured an accelerometer , gyroscope , camera , Near - field
communications ( NFC ) , and built - in microphone , similar those in the Nintendo 3DS . The Nintendo Switch Console in the Dock with Red and Blue Joy - Con
controllers . On July 11 , 2015 , Satoru Iwata died from a bile duct tumor at the age of 55 .
</item 19>

<item 20>
Founded in Kyoto in 1889 making hanafuda cards, Nintendo evolved through toys and arcade games into a global gaming company, with landmark systems including the
NES, Game Boy, SNES, Wii and Switch. The Mega Drive sold about 40 million units, below SNES sales. Wii U launched in 2012 with an innovative touchscreen
controller; the portable-focused Switch followed in 2017. Leadership passed from Hiroshi Yamauchi to Satoru Iwata, then Tatsum
</item 20>
=== END ITEM id=531d49ce922e01a5 ===

=== ITEM id=c76fe4862cdd4a16 ===
Gold sentences and facts:
Sentence 0: Mr. Wilson's Cabinet of Wonder: Pronged Ants, Horned Humans, Mice on Toast, and Other Marvels of Jurassic Technology is a book by Lawrence Weschler primarily about the Museum of Jurassic Technology and, more broadly, the history and role of museums.
  Fact 0.0: Mr. Wilson's Cabinet of Wonder: Pronged Ants, Horned Humans, Mice on Toast, and Other Marvels of Jurassic Technology is a book.
  Fact 0.1: Lawrence Weschler wrote Mr. Wilson's Cabinet of Wonder.
  Fact 0.2: Mr. Wilson's Cabinet of Wonder is primarily about the Museum of Jurassic Technology.
  Fact 0.3: Mr. Wilson's Cabinet of Wonder is more broadly about the history and role of museums.
Sentence 1: The Museum of Jurassic Technology is a museum located at 9341 Venice Boulevard in the Palms district of Los Angeles, California.
  Fact 1.0: The Museum of Jurassic Technology is a museum.
  Fact 1.1: The Museum of Jurassic Technology is located at 9341 Venice Boulevard.
  Fact 1.2: The Museum of Jurassic Technology is in the Palms district of Los Angeles, California.

Retrieved items:
<item 1>
Witmer Stone
His outstanding botanical contribution was "The Plants of Southern New Jersey", published in 1911.

 Stone spent many summers at Cape May, New Jersey, summering there annually starting in 1916.

 He is best remembered for his two-volume classic "Bird Studies at Old Cape May", which was published by the DVOC in 1937, two years before his death.
</item 1>

<item 2>
Primeval Whirl
Primeval Whirl is a steel wild mouse roller coaster at Disney's Animal Kingdom at the Walt Disney World Resort.

 The ride is a spinning roller coaster purchased from Reverchon Industries.

 The ride is part of Chester and Hester's Dino-Rama, which is itself part of DinoLand U.S.A. It is a roller coaster in the "Mild But Wild Thrills" category.

 It has cars that spin in circles while traveling on tracks, permitting the ride experience to vary greatly each time it is ridden.

 The ride features 13 cars, each seating up to 4 riders.
</item 2>

<item 3>
Gate of Ivory, Gate of Horn
Gate of Ivory, Gate of Horn is a fantasy novel by British author Robert Holdstock.

 It was originally published in the United States in 1997 (and in the United Kingdom under the title "Gate of Ivory" in 1998.)

 The story is a prequel to "Mythago Wood" and explores Christian Huxley's quest into Ryhope Wood and the apparent suicide of his mother, Jennifer Huxley.

 The title of the book refers to the gates of horn and ivory described in both Homer's "Odyssey" and Virgil's "Aeneid".
</item 3>

<item 4>
Merlin's Wood
Merlin's Wood; or, The Vision of Magic is a short novel by British writer Robert Holdstock, first published in the United Kingdom in 1994.

 The novel is considered part of the "Mythago Wood" cycle, but takes place in Brittany, France instead of Herefordshire, England.

 The work has all new characters and focuses on the mythical birthplace and burial site of Merlin, the magical wood Brocéliande.

 Brocéliande is a smaller version of Ryhope wood where British myth predominates.
</item 4>

<item 5>
Mr. Wilson's Cabinet of Wonder
Mr. Wilson's Cabinet of Wonder: Pronged Ants, Horned Humans, Mice on Toast, and Other Marvels of Jurassic Technology is a book by Lawrence Weschler primarily
about the Museum of Jurassic Technology and, more broadly, the history and role of museums.
</item 5>

<item 6>
A Wind in the Door
A Wind in the Door is a young adult science fantasy novel by Madeleine L'Engle.

 It is a companion book to "A Wrinkle in Time", and part of the Time Quintet.
</item 6>

<item 7>
Tudor's Biscuit World
Tudor's Biscuit World is a restaurant chain based in Huntington, West Virginia, most commonly found in West Virginia.

 Many West Virginia locations share a building with Gino's Pizza and Spaghetti, although the chain is more extensive than Gino's (which is exclusive to West
Virginia), having locations in southern Ohio, eastern Kentucky, and southwestern Virginia.

 In 2016 a franchise was opened in Panama City, Florida.

 Tudor's serves biscuits, biscuit sandwiches, homestyle breakfasts and dinners, muffins, and several side dishes.

 The chain was originally based in Charleston, West Virginia and many of the biscuit sandwiches are named for sports teams of interest in that area, including
teams at Marshall University, West Virginia University, and The University of Charleston.
</item 7>

<item 8>
Graph query row:
city: Los Angeles
connection: ['FROM_CHUNK', 'FROM_CHUNK']
</item 8>

<item 9>
Castle Park (amusement park)
Castle Park, formerly Castle Amusement Park, is a 25-acre amusement park and family amusement center located in Riverside, California.

 The park utilizes a medieval "castle" theme and includes attractions such as a miniature golf course, arcade, and 27 amusement rides including three roller
coasters such as "Merlin's Revenge", a junior rollercoaster, "Screamin' Demon" a spinning Wild Mouse rollercoaster, and "Little Dipper", a children's
rollercoaster.

 The main "castle" themed building, houses the arcade as well as its only dark ride; "Ghost Blasters", an interactive attraction, designed by Sally Corporation,
which can also be found at other amusement parks throughout North America.

 The park was designed, built and operated by Bud Hurlbut, who designed several rides at Knott's Berry Farm.

 Castle Park is currently owned and operated by Palace Entertainment.
</item 9>

<item 10>
David Hildebrand Wilson
David Hildebrand Wilson is the co-founder, along with his wife, Diana Wilson, of the enigmatic Museum of Jurassic Technology in Los Angeles, California.

 After high school, Wilson enrolled at Kalamazoo College where he majored in urban entomology with a minor in art.

 He received an MFA in Experimental Animation from the California Institute of the Arts in 1976.

 He was awarded the MacArthur Fellowship and the Creative Capital Moving Image Award in 2001.

 He and his museum are the subject of the book, "Mr. Wilson's Cabinet of Wonder", published in 1995.
</item 10>

<item 11>
Imperial War Museum
Imperial War Museums (IWM) is a British national museum organisation with branches at five locations in England, three of which are in London.

 Founded as the Imperial War Museum in 1917, the museum was intended to record the civil and military war effort and sacrifice of Britain and its Empire during
the First World War.

 The museum's remit has since expanded to include all conflicts in which British or Commonwealth forces have been involved since 1914.

 As of 2012, the museum aims "to provide for, and to encourage, the study and understanding of the history of modern war and 'wartime experience'".
</item 11>

<item 12>
Museum of Jurassic Technology
The Museum of Jurassic Technology is a museum located at 9341 Venice Boulevard in the Palms district of Los Angeles, California.

 It was founded by David Hildebrand Wilson and Diana Drake Wilson (husband and wife) in 1988.
</item 12>

<item 13>
The Lost City (Dungeons &amp; Dragons)
The Lost City (B4) is a "Dungeons & Dragons" adventure module by Tom Moldvay.

 It was first published by TSR in 1982 and was designed as a stand-alone adventure for use with the "Dungeons & Dragons Basic Set".

 The working title for the module was "The Lost City of Cynidecia".

 Moldvay designed the module to give novice Dungeon Masters experience fleshing out adventures and is only partially complete.

 The module is described as a low-level scenario, in which the only hope of the player characters' survival can be found in a ruined city slowly rising out of
the sands.

 The adventure is set inside a huge step pyramid, with the lower pyramid only sketched out and the city itself described with a list of the major areas and a
map.

 The adventure’s main villain is Zargon, a giant one-eyed monster and his minions.

 The entire double pyramid, not including the city, contains over 100 rooms.
</item 13>

<item 14>
Hagop Sandaldjian
Hagop Sandaldjian (1931–1990) was an Egyptian-born Armenian American musician and microminiature sculptor, best known for his tiny art pieces displayed at the
Museum of Jurassic Technology in Los Angeles, California.

 Sandaldjian's creations included a carving of Mount Ararat on a grain of rice; a crucifix in which a minute golden figure of Jesus hangs upon a cross made from
a bisected strand of Sandaldjian's own hair; and recreations of Disney figures (Snow White and the Seven Dwarfs or Mickey Mouse, for example) or historical
figures (such as Napoleon or Pope John Paul II) presented in the eye or on the tip of a needle.
</item 14>

<item 15>
Rice Northwest Museum of Rocks and Minerals
The Rice Northwest Museum of Rocks and Minerals is a non-profit museum in Hillsboro, Oregon, United States.

 Located just north of the Sunset Highway on the northern edge of Hillsboro, the earth science museum is in the Portland metropolitan area.

 Opened in 1997, the museum’s collections date to the 1930s with the museum housed in a home built to display the rock and mineral collections of the museum
founders.

 The ranch style home is listed on the National Register of Historic Places, the first of its kind listed in Oregon.

 In 2015 the museum became a Smithsonian Affiliate museum.
</item 15>

<item 16>
John G. Wilson
John Guy Wilson (1842–1892) was a Manchester, UK patent agent and the founder of Wilson Gunn, one of the oldest firms of Patent and Trade Mark Attorneys in the
UK.

 John G. Wilson built up the business until his death in the 1890s.

 As a side line he acted as agent to the Alliance Insurance Company.

 There is no record that Mr. Wilson ever became a member of the Chartered Institute of Patent Agents.
</item 16>

<item 17>
Big Wilson
Big Wilson (born Malcolm John Wilson, Jr.; October 3, 1924 – October 5, 1989) was an American radio personality.

 He worked as a disc jockey at WNBC AM in New York City from the early 1960s until 1974 and moved to Miami in 1975 where he worked for WIOD and WCIX-TV.

 He was one of the last two hosts of the NBC network program Monitor.

 Prior to moving to NYC, Wilson and his wife Jody lived in a riverfront home in Rocky River, Ohio.

 He commuted to Cleveland where he was the leading radio personality for some years.

 Tim Conway and other well-known persons visited their home.
</item 17>

<item 18>
Imperial War Museum (disambiguation)
The Imperial War Museum is a British national museum organisation with branches at five locations in England.
</item 18>

<item 19>
Witmer Stone
Witmer Stone (September 22, 1866 – May 24, 1939) was an American ornithologist, botanist, and mammalogist, and was considered one of the last of the “great
naturalists.”

 Stone is remembered principally as an ornithologist.

 He was president of the American Ornithologists’ Union (AOU) 1920–23, and was editor of the AOU’s periodical "The Auk" 1912–1936.

 He spearheaded the production of the 4th edition of the AOU checklist, published in 1931.

 He worked for over 50 years in the Ornithology Department at the Academy of Natural Sciences of Philadelphia, eventually serving as Director of the
institution.

 Stone was one of the founding members of the Delaware Valley Ornithological Club (DVOC) in 1890 and was actively involved in the organization for the remainder
of his life.

 Stone was one of only two scientists (Joseph Grinnell was the other) to serve as president of both the AOU and the American Society of Mammalogists, and he
co-authored two popular books about mammals.
</item 19>

<item 20>
Dudley Zoo
Dudley Zoological Gardens is a 40 acre zoo located within the grounds of Dudley Castle in the town of Dudley, in the Black Country region of the West Midlands,
England.

 The Zoo opened to the public on 18 May 1937.

 Dudley Zoo is owned and operated by Dudley and West Midlands Zoological Society, founded in 1935 and a registered charity.
</item 20>
=== END ITEM id=c76fe4862cdd4a16 ===

=== ITEM id=527fe6bc97f38fbe ===
Gold sentences and facts:
Sentence 0:  All matches were played at HC Davos's home arena, Eisstadion Davos.
  Fact 0.0: All matches were played at the home arena of HC Davos.
  Fact 0.1: The home arena of HC Davos is Eisstadion Davos.
Sentence 1: Hockey Club Davos is a professional Swiss ice hockey club based in Davos, Switzerland.
  Fact 1.0: Hockey Club Davos is a professional Swiss ice hockey club.
  Fact 1.1: Hockey Club Davos is based in Davos, Switzerland.

Retrieved items:
<item 1>
Stadio del Ghiaccio Gianmario Scola
Stadio del Ghiaccio Gianmario Scola is an indoor sporting arena in Canazei, Italy.

 The capacity of the arena is 3,500 spectators.

 It is the home arena of the Sportiva Hockey Club Fassa ice hockey team of the Serie A ice hockey league.

 The arena also hosted games during the 1994 World Ice Hockey Championships along with the Forum di Assago in Milan and the PalaOnda in Bolzano.
</item 1>

<item 2>
1992 Stanley Cup Finals
The 1992 Stanley Cup Finals NHL championship series was contested by the Prince of Wales Conference and defending Stanley Cup champion Pittsburgh Penguins and
the Clarence Campbell Conference champion Chicago Blackhawks.

 The Blackhawks were appearing in their first Finals since .

 After the Blackhawks jumped to an early 4–1 lead in the first game of the series, Mario Lemieux and the Penguins came back to win the game, sweep the series in
four games, and win their second consecutive and second overall Stanley Cup.

 It was the 99th year of the Stanley Cup, and the first to extend into the month of June.

 It was the last final for Chicago Stadium as it closed in 1994.
</item 2>

<item 3>
2015 Spengler Cup
The 89th Spengler Cup was an ice hockey competition held in Davos, Switzerland between 26 and 31 December 2015.

 All matches were played at HC Davos's home known as Vaillant Arena.

 Six competing teams were split into two groups of three (in the round-robin series).

 The two groups, named Torriani and Cattini, are named after legendary Swiss hockey players Richard 'Bibi' Torriani and the Cattini brothers, Hans and
Ferdinand.
</item 3>

<item 4>
Montreal Victorias
The Victoria Hockey Club of Montreal, Quebec, Canada was an early men's amateur ice hockey club.

 Its date of origin is ascribed to either 1874, 1877 or 1881, making it either the first or second organized ice hockey club after McGill University.

 The club played at its own rink, the Victoria Skating Rink in Montreal.

 The club was winners of the Stanley Cup in 1895 and held it except for a period in 1896 until 1899.

 The club remained amateur, splitting from the ranks of teams turned professional in 1908.

 The amateur hockey club was the first winner of the Allan Cup and continued in play until 1939 after its 65th season.

 The club often also fielded junior and intermediate teams.
</item 4>

<item 5>
Vaillant Arena
Vaillant Arena (Eisstadion Davos) is an arena in Davos, Switzerland.

 It is primarily used for ice hockey and is the home arena of HC Davos.

 It holds 7,080 people, of which 3,280 are seated.

 Every year the Spengler Cup is played in this arena.
</item 5>

<item 6>
List of Storhamar Dragons seasons
The Storhamar Dragons are a Norwegian ice hockey club based in Hamar.

 They are members of the highest Norwegian ice hockey league, Eliteserien (known as GET-ligaen for sponsorship reasons).

 Their home arena has been Hamar OL-Amfi since 1992.

 Ice hockey in Hamar was first played in 1955 by boys who had been inspired by the 1952 Winter Olympics in Oslo.

 This became the basis of Storhamar Ishockey, which was founded in 1957 as a department of the sports club Storhamar IL.

 Since 1998, they have been marketing themselves as the Storhamar Dragons.

 As of 2010, they have completed thirty seasons in the Eliteserien, winning 670 regular season games and seven league titles.
</item 6>

<item 7>
1982 U.S. Pro Indoor – Doubles
Marty Riessen and Sherwood Stewart were the defending champions, but Riessen did not participate this year.

 Stewart partnered Ferdi Taygan, finishing runner-up.
</item 7>

<item 8>
The material surveys hockey history and milestones: the NHL formed in 1917 after the NHA’s collapse and became the Stanley Cup’s sole major-league competitor.
Montreal Canadiens, founded in 1909, have won a record 24 Cups. Finals highlights include Montreal’s 1931 repeat; Islanders’ 1983 fourth straight title,
followed by Edmonton’s first Cup in 1984; Pittsburgh’s 1992 sweep; and Detroit’s 1998 sweep of Washington. Mario Lemieux starred
</item 8>

<item 9>
Marc Rosset
Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at
the 1992 Olympic Games.

 He also won one Grand Slam doubles title at the French Open in 1992 partnering compatriot Jakob Hlasek.
</item 9>

<item 10>
1992 Spengler Cup
The 1992 Spengler Cup was held in Davos, Switzerland, between December 26, 1992, and December 31, 1992.

 All matches were played at HC Davos's home arena, Eisstadion Davos.

 The final was won 6-5 by Team Canada over Färjestad BK.
</item 10>

<item 11>
1982 Donnay Indoor Championships
The 1982 Donnay Indoor Championships was a men's tennis tournament played on indoor carpet courts in Brussels in Belgium the event was part of the 1982 Volvo
Grand Prix.

 The tournament was held from 8 March through 14 March 1982.

 Third-seeded Vitas Gerulaitis won the singles title.
</item 11>

<item 12>
2016 Spengler Cup
The 90th Spengler Cup was an ice hockey competition being held in Davos, Switzerland between 26 and 31 December 2016.

 All matches were played at HC Davos's home known as Vaillant Arena.

 Six competing teams were split into two groups of three (in the round-robin series).

 The two groups, named Torriani and Cattini, are named after legendary Swiss hockey players Richard 'Bibi' Torriani and the Cattini brothers, Hans and
Ferdinand.
</item 12>

<item 13>
The 2015 Macedonian Supercup ended 1–1 after extra time; Vardar beat Rabotnički 4–3 on penalties. American defenseman Zach Bogosian, drafted third overall in
2008, played for Buffalo and represented the U.S. in 2009. Davos’s Vaillant Arena hosts HC Davos and the annual Spengler Cup, founded in 1923. The 1992 final:
Canada defeated Färjestad
</item 13>

<item 14>
1984 Stanley Cup Finals
This would be the second of eight consecutive Finals contested by a team from Alberta (the Oilers appeared in six, the Calgary Flames in two), and the first of
five consecutive Finals to end with the Cup presentation on Alberta ice (the Oilers won four times, the Montreal Canadiens one).
</item 14>

<item 15>
The entries describe sports teams, venues, parks, and communities: Seattle Sounders FC 2, a Sounders reserve team founded in 2014; Charlotte Hornets; London
Skolars; Sacramento Republic FC, 2014 USL champions seeking MLS expansion; and several baseball, racing, and pipe-band organizations. Facilities include
Boston’s TD Garden, Braves Field site, and Camden Yards complex; BYU’s Smith Fieldhouse; Campeche’s Estadio Nelson Barrera; and Sacramento’s Papa
</item 15>

<item 16>
1998 Stanley Cup Finals
The 1998 Stanley Cup Finals was the championship series of the National Hockey League's (NHL) 1997–1998 season, and the culmination of the 1998 Stanley Cup
playoffs.

 It was contested by the Western Conference champion and defending Stanley Cup champion Detroit Red Wings and the Eastern Conference champion Washington
Capitals.

 It was the 105th year of the Stanley Cup being contested.

 The series was the Capitals' first appearance in a Stanley Cup Final since the franchise's inception in 1974.

 The Red Wings won the series for the second year in a row, four games to none.

 It was the Wings' ninth Stanley Cup, and the most recent time when a Finals concluded with a sweep (as of 2017).

 This was also the last time until that a Stanley Cup Finals ended after an NBA Finals in the same season had concluded.
</item 16>

<item 17>
1983 Stanley Cup Finals
The 1983 Stanley Cup Finals was contested by the Edmonton Oilers in their first-ever Finals appearance and the defending champion New York Islanders, in their
fourth, and fourth consecutive, Finals appearance.

 The Islanders would win the best-of-seven series four games to none, to win their fourth-straight and fourth-overall Stanley Cup.

 It was also the fourth straight Finals of post-1967 expansion teams, and the first involving a former World Hockey Association (WHA) team.

 This is also the most recent time that a defending Stanley Cup champion has won the cup four years in a row, and also the first (and, to date, only) time a
North American professional sports team has won four consecutive titles in any league competition with more than twenty teams.

 Since 1983, no professional sports team on the continent has managed to win four straight championships and no NHL team has won more than two consecutive
championships (most recently the Pittsburgh Penguins in and ).
</item 17>

<item 18>
Spengler Cup
The Spengler Cup is an annual invitational ice hockey tournament held in Davos, Switzerland.

 First held in 1923, the Spengler Cup is often cited as the oldest invitational ice hockey tournament in the world.

 The event is hosted by the Swiss team HC Davos and played each year in Davos, Switzerland, between Christmas (December 25) and New Year's Day.

 Currently, all games are held at Vaillant Arena.
</item 18>

<item 19>
Fife Flyers
Fife Flyers Ice Hockey Club is the oldest professional ice hockey club in the UK, established in 1938.

 The Flyers play their home games at Fife Ice Arena in Kirkcaldy which has a capacity of just Over 3000 (seated and standing).

 The arena is home to not only Fife Flyers, who play in the Elite Ice Hockey League but also to Kirkcaldy Junior Ice Hockey Club.

 Traditionally many of the Flyers' players have come up through the junior ranks to play at a professional level.
</item 19>

<item 20>
HC Davos
Hockey Club Davos is a professional Swiss ice hockey club based in Davos, Switzerland.

 Davos plays in the National League (NL).

 The team is usually a strong force in the league and often bolster their roster with Swiss national team players and players who once played for National
Hockey League teams.

 HC Davos also has hosted the annual Spengler Cup tournament, an invitational competition, since 1923.
</item 20>
=== END ITEM id=527fe6bc97f38fbe ===

=== ITEM id=6a501c448f4c133b ===
Gold sentences and facts:
Sentence 0:  He is best known for his roles in "How To Be Indie" (2009–2011), "Wingin' It" (2010–2013), "" (2012–2013), and "Open Heart" (2015).
  Fact 0.0: The person described is best known for a role in 'How To Be Indie' (2009–2011).
  Fact 0.1: The person described is best known for a role in 'Wingin' It' (2010–2013).
  Fact 0.2: The person described is best known for a role in an untitled work (2012–2013).
  Fact 0.3: The person described is best known for a role in 'Open Heart' (2015).
Sentence 1: Open Heart is a 2015 American-Canadian mystery-drama television series produced by the Epitome Pictures unit of DHX Media in association with marblemedia.
  Fact 1.0: Open Heart is a 2015 television series.
  Fact 1.1: Open Heart is an American-Canadian television series.
  Fact 1.2: Open Heart is a mystery-drama television series.
  Fact 1.3: Open Heart was produced by the Epitome Pictures unit of DHX Media.
  Fact 1.4: Open Heart was produced in association with marblemedia.

Retrieved items:
<item 1>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 1>

<item 2>
Allison Miller
Allison Miller (born September 2, 1985) is an American actress.

 She is best known for playing Michelle Benjamin on the NBC series "Kings", Skye Tate on the Fox series "Terra Nova", and Carrie on the NBC series "Go On".

 She starred as Laura Larson on the Syfy television series "Incorporated".
</item 2>

<item 3>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 3>

<item 4>
Dean Winchester
Dean Winchester is a fictional character and one of the two protagonists of the American drama television series "Supernatural".

 He is portrayed by Jensen Ackles.

 Other versions of the character having been portrayed by Hunter Brochu (toddler), Ridge Canipe (child), Nicolai Lawton-Giustra (pre-teen), Brock Kelly and
Dylan Everett (teen), and Chad Everett (elderly).
</item 4>

<item 5>
Frenemies (film)
Frenemies is a 2012 teen comedy-drama television film and anthology based on the novel of the same name by Alexa Young which premiered on Disney Channel.

 It features an ensemble cast starring Bella Thorne, Zendaya, Stefanie Scott, Nick Robinson, Mary Mouser and features Connor Price, Jascha Washington and Dylan
Everett.

 The film follows three pairs of teenage friends that go from friends to enemies and back again.

 The film was directed by Daisy Mayer and written by Dava Savel, Wendy Weiner, and Jim Krieg.

 The Disney Channel Original Movie premiered on January 13, 2012 in the United States and Canada.
</item 5>

<item 6>
Open Heart (TV series)
Open Heart is a 2015 American-Canadian mystery-drama television series produced by the Epitome Pictures unit of DHX Media in association with marblemedia.

 It first aired on January 20, 2015, on TeenNick in the United States and previously on YTV; now currently on ABC Spark in Canada.
</item 6>

<item 7>
Dan Flannery
Arthur Daniel Flannery (born March 10, 1944) is an American actor from Evanston, Illinois.

 He has played roles in several movies, short films, and T.V. shows from a variety of genres including drama, action, and thriller.

 His filmography includes The Straight Story (1999), and Contagion (2011) and T.V. series such as Empire (2015 TV series) and Boss (2011-2012).
</item 7>

<item 8>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 8>

<item 9>
Everest (2015 film)
Everest is a 2015 British-American biographical adventure film directed and co-produced by Baltasar Kormákur, co-produced by Tim Bevan, Eric Fellner, Nicky
Kentish Barnes, Tyler Thompson and Brian Oliver and written by William Nicholson and Simon Beaufoy, adapted from Beck Weathers' memoir "Left for Dead: My
Journey Home from Everest" (2000).

 It stars an ensemble cast of Jason Clarke, Josh Brolin, John Hawkes, Robin Wright, Michael Kelly, Sam Worthington, Keira Knightley, Emily Watson, and Jake
Gyllenhaal.

 It is based on the real events of the 1996 Mount Everest disaster, and focuses on the survival attempts of two expedition groups, one led by Rob Hall (Clarke)
and the other by Scott Fischer (Gyllenhaal).
</item 9>

<item 10>
Kate Berlant
Kate Berlant (born July 16, 1987) is an American stand-up comedian, actress, and writer.

 She is known for appearing on "The Meltdown with Jonah and Kumail" and starring in an episode of the Netflix original series "".

 With John Early, Berlant created the Vimeo original series "555" produced by Abso Lutely Productions.

 Her father is the artist Tony Berlant.
</item 10>

<item 11>
Josh Charles
Joshua Aaron "Josh" Charles (born September 15, 1971) is an American stage, film and television actor.

 He is best known for the roles of Dan Rydell on "Sports Night;" Will Gardner on "The Good Wife", which earned him two Primetime Emmy Award nominations; and his
early work as Knox Overstreet in "Dead Poets Society".
</item 11>

<item 12>
Don't Stop Believing (TV series)
Don't Stop Believing is a British television talent show that aired on Channel 5 in summer 2010.

 It was inspired by the musical comedy-drama "Glee", which airs in the United States on the Fox network.

 The series featured live shows in which musical performance groups competed against each other, with viewers voting on the winner.

 Solo singers were also sought to join a group to represent the United Kingdom on the American glee club circuit.

 The show was hosted by Emma Bunton, and judged by Anastacia, Duncan James, Tamzin Outhwaite and Charles "Chucky" Klapow.

 The programme was shown in simulcast on Irish TV channel 3e and repeated a week later on parent channel TV3 Ireland.

 The show was not renewed for a second series due to low ratings.
</item 12>

<item 13>
Wingin' It
Wingin' It (originally titled Angel on Campus prior to its debut) is a Canadian teen sitcom which aired on Family.

 The series was produced by Temple Street Productions in association with Family.

 It stars Demetrius Joyette and Dylan Everett.

 This show included guest-stars from other Family Channel shows such as "The Latest Buzz".

 It was announced that the series was renewed for a third season on June 13, 2011.

 Family announced that the series is not planned for a fourth season.
</item 13>

<item 14>
The Runaways (film)
The Runaways is a 2010 American drama film about the 1970s rock band of the same name written and directed by Floria Sigismondi.

 It is based on the book "Neon Angel: A Memoir of a Runaway" by the band's original lead vocalist Cherie Currie.

 The film stars Dakota Fanning as Currie, Kristen Stewart as rhythm guitarist and vocalist Joan Jett, and Michael Shannon as record producer Kim Fowley.

 "The Runaways" depicts the formation of the band in 1975 and focuses on the relationship between Currie and Jett until Currie's departure from the band.

 The film grossed about $4.7 million worldwide and received generally favorable reviews from critics.
</item 14>

<item 15>
Dylan Everett
Dylan Everett (born January 24, 1995) is a Canadian actor.

 He is best known for his roles in "How To Be Indie" (2009–2011), "Wingin' It" (2010–2013), "" (2012–2013), and "Open Heart" (2015).
</item 15>

<item 16>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 16>

<item 17>
Dominic West
Dominic Gerard Francis Eagleton West (born 15 October 1969) is an English actor, director, and musician.

 He is best known for playing Jimmy McNulty in "The Wire", and won the British Academy Television Award for Best Actor at the 2012 British Academy Television
Awards for portraying serial killer Fred West in "Appropriate Adult".

 He stars as Noah Solloway on the Showtime drama series "The Affair", for which he has received a Golden Globe nomination.
</item 17>

<item 18>
Rachelle Lefevre
Rachelle Lefevre ( ; born February 1, 1979) is a Canadian actress.

 She has starred in the television series "Big Wolf on Campus" and had recurring roles in "What About Brian", "Boston Legal", and "Swingtown".

 She played the vampire Victoria Sutherland in the first two films of the "Twilight" saga, before being replaced by Bryce Dallas Howard in the third
installment, "", due to scheduling conflicts with her role in the film "Barney's Version".

 In 2011, she starred in the ABC medical drama "Off the Map", followed by the CBS series "A Gifted Man" (2011–2012) and "Under the Dome" (2013–2015).
</item 18>

<item 19>
Zachary Throne
Zachary Throne (born April 3, 1967 in Hollywood, California) is an American actor and musician who has appeared in a wide number of television, film and stage
productions and on numerous rock, pop and soundtrack albums.

 Throne is a self-taught, musician who sings, plays guitar, bass, drums, and piano – and is self-taught on all instruments.

 He is the son of Malachi Throne and Judith Merians and is the brother of Joshua Throne.

 He earned a Gold record in 1992 for his work on the soundtrack album to the television series "The Heights", on which he performed guitars, bass, piano and
vocals as well as co-starred in the series.

 The album yielded a hit single, "How Do You Talk To An Angel" (on which Zachary performed on) that was #1 on "Billboard" for two weeks in November 1992.

 As an actor, Zachary is best known for playing the recurring role of "Howard", the radio station manager/drug dealer on "Beverly Hills 90210" and for playing
"Danny" on the FOX series, "Party Of Five".
</item 19>

<item 20>
Zooey Deschanel filmography
American actress Zooey Deschanel made her film debut in the 1999 comedy feature "Mumford".

 She went on to gained public attention by co-starred in the comedy-drama "Almost Famous" (2000), the independent drama "Manic" (2001), opposite Joseph
Gordon-Levitt, and the comedy-drama "The Good Girl" (2002).

 She landed her first major role as a 18-year-old virgin in the romantic drama "All the Real Girls" (2003), for which she was nominated for an Independent
Spirit Award for Best Female Lead.

 Deschanel's biggest commercial success, as of 2017, came with the Christmas-fantasy film "Elf" (also in 2003), which grossed over $220 million worldwide.
</item 20>
=== END ITEM id=6a501c448f4c133b ===

=== ITEM id=22c3a32f5515dafe ===
Gold sentences and facts:
Sentence 0: "Moho House" is the twenty first episode of the twenty-eighth season of the animated television series "The Simpsons", and the 617th episode of the series overall.
  Fact 0.0: Moho House is the twenty-first episode of the twenty-eighth season of the animated television series The Simpsons.
  Fact 0.1: Moho House is the 617th episode of The Simpsons overall.
  Fact 0.2: The Simpsons is an animated television series.
Sentence 1:  On May 4, 2015, Fox announced that "The Simpsons" had been renewed for season 28.
  Fact 1.0: Fox announced on May 4, 2015.
  Fact 1.1: Fox announced that The Simpsons had been renewed for season 28.

Retrieved items:
<item 1>
Mona Leaves-a
"Mona Leaves-a" is the nineteenth episode of "The Simpsons"<nowiki>'</nowiki> nineteenth season.

 It originally aired on the Fox network in the United States on May 11, 2008.

 The episode features the death of Homer's mother, Mona Simpson.

 Homer is reunited with his mother, Mona, but is not willing to forgive her for all the times she left him as a child.

 When she dies, a guilt-ridden Homer attempts to make it up to her by fulfilling her final wishes.

 It was written by Joel H. Cohen and directed by Mike B. Anderson and Ralph Sosa.

 Glenn Close makes her third appearance as Mona Simpson, and Lance Armstrong has a cameo as himself.
</item 1>

<item 2>
The Simpsons Spin-Off Showcase
"The Simpsons Spin-Off Showcase" is the twenty-fourth episode of the eighth season of "The Simpsons".

 It originally aired on the Fox network in the United States on May 11, 1997.

 The episode centers on fictional pilot episodes of non-existent television series derived from "The Simpsons", and is a parody of the tendency of networks to
spin off characters from a hit series.

 As such it includes references to many different TV series.

 The first fictional spin-off is "Chief Wiggum P.I.", a cop-drama featuring Chief Wiggum and Seymour Skinner.

 The second is "The Love-matic Grampa", a sitcom featuring Moe Szyslak who receives dating advice from Abraham Simpson, whose ghost is possessing a love testing
machine.

 The final segment is "The Simpson Family Smile-Time Variety Hour", a variety show featuring the Simpson family except for Lisa, who has been replaced.
</item 2>

<item 3>
The material compiles reference entries on TV episodes, series, performers, and toys. It highlights *The Simpsons* episode “Moho House” and stories involving
Moe, Mona, Lisa, Bart, and Homer; *South Park* episodes and its 2017 season premiere; and episodes or histories of *Studio 60*, *The Office*, and *Two and a
Half Men*. Other entries cover HGTV’s *Design Star*, sketch comedies *In Living Color*, *Friends of
</item 3>

<item 4>
SpongeBob SquarePants (season 3)
The third season of the American animated television series "SpongeBob SquarePants", created by Stephen Hillenburg, aired on Nickelodeon from October 5, 2001 to
October 11, 2004, and consists of 20 episodes.

 The series chronicles the exploits and adventures of the title character and his various friends in the fictional underwater city of Bikini Bottom.

 The season was executive produced by series creator Hillenburg, who also acted as the showrunner.

 Hillenburg halted production on the show to work on the 2004 film adaptation of the series, "The SpongeBob SquarePants Movie".

 After production on the film, Hillenburg resigned from the show as its showrunner, and appointed staff writer Paul Tibbitt to overtake the position.

 Season 3 was originally set to end the series after the release of the film, but the success prevented the series from ending, leading to a fourth season.
</item 4>

<item 5>
Moho House
"Moho House" is the twenty first episode of the twenty-eighth season of the animated television series "The Simpsons", and the 617th episode of the series
overall.

 It aired in the United States on Fox on May 7, 2017.
</item 5>

<item 6>
SpongeBob SquarePants (season 4)
The fourth season of the American animated television series "SpongeBob SquarePants", created by former marine biologist and animator Stephen Hillenburg, aired
on Nickelodeon from May 6, 2005 to July 24, 2007, and contained 20 episodes, beginning with the episodes "Fear of a Krabby Patty" and "Shell of a Man".

 The series chronicles the exploits and adventures of the title character and his various friends in the fictional underwater city of Bikini Bottom.

 The season was executive produced by series creator Hillenburg, while writer Paul Tibbitt acted as the supervising/co-executive producer and showrunner.

 The show underwent a hiatus on television as Hillenburg halted the production in 2002 to work on the film adaptation of the series, "The SpongeBob SquarePants
Movie".

 Once the film was finalized and the previous season had completed broadcast on television, Hillenburg wanted to end the show, but the success of the series led
to more episodes, so Tibbitt took over Hillenburg's position as showrunner and began working on a fourth season for broadcast in 2005.
</item 6>

<item 7>
South Park (season 10)
The tenth season of "South Park", an American animated television series created by Trey Parker and Matt Stone, began airing on March 22, 2006.

 The tenth season concluded after 14 episodes on November 15, 2006.

 This is the first season in which Kenny does not die and the last season featuring Isaac Hayes (the voice of Chef) as Hayes quit the show following the
backlash behind season nine's "Trapped in the Closet" episode.

 This season also had a minor controversy when the Halloween episode "Hell on Earth 2006" depicted "The Crocodile Hunter's" Steve Irwin with a stingray lodged
in his chest getting thrown out of Satan's Halloween party for not being in costume.

 Episode 2 in this season is the last one with the Braniff Airlines logo.

 All the episodes in this season were written and directed by Trey Parker.
</item 7>

<item 8>
Homer Simpson, This Is Your Wife
"Homer Simpson, This Is Your Wife" is the fifteenth episode of the seventeenth season of the American animated television sitcom "The Simpsons".

 It originally aired on the Fox network in the United States on March 26, 2006, and was watched by around ten million people during that broadcast.

 In the episode, Homer signs the Simpson family up for a reality show in which the mothers of two families switch places.

 Marge gets to live with a friendly man named Charles and his perfect son, while Homer, Bart, and Lisa must spend time with Charles' strict wife Verity.
</item 8>

<item 9>
“Moho House,” episode 21 of *The Simpsons*’ 28th season and the series’ 617th episode, aired May 7, 2017. The material also surveys the show’s seasons,
episodes, characters, shorts, theme music, and comics. Featured stories include Moe’s stolen Flaming Homer recipe, Mona Simpson’s appearances and death, the
family’s whale rescue, and episodes centered on Lisa, Bart, Homer, and their Springfield neighbors.
</item 9>

<item 10>
Girly Edition
"Girly Edition" is the twenty-first episode in the ninth season of the American animated television series "The Simpsons".

 It originally aired on the Fox network in the United States on April 19, 1998.

 In the episode, Lisa and Bart Simpson must co-anchor a new news program, though when Bart is seen as a more successful news anchor, Lisa becomes jealous and
seeks revenge.

 Meanwhile, in the subplot, Homer Simpson gets a monkey helper because of his laziness.

 "Girly Edition" was the first episode written by Larry Doyle and was directed by Mark Kirkland.

 Much of the subplot was inspired by the film "Monkey Shines".

 Critics gave the episode positive reviews and it was well received by Lisa's voice actress Yeardley Smith.
</item 10>

<item 11>
HGTV Design Star S3 (2008): Katrina-home finale; Jennifer Bertrand won a viewer vote and her own show. Friends of the People (2014): TruTV’s first sketch
series, with 10 episodes and former In Living Color revival cast members. In Living Color (1990–94): Wayans-created Fox series, notable for Black-centered humor
and disputes with executives. Key & Peele (2012–15): 53 episodes across five seasons, plus a Super
</item 11>

<item 12>
Homer to the Max
"Homer to the Max" is the thirteenth episode of "The Simpsons"<nowiki>'</nowiki> tenth season.

 It originally aired on the Fox network in the United States on February 7, 1999.

 In the episode, Homer discovers that a new television show, "Police Cops", has a hero also named Homer Simpson.

 He is delighted with the positive attention he receives because of his name, but when the television character is rewritten from a hero to a bumbling idiot, he
is mocked and taunted, so he changes his name to "Max Power" to rid himself of the negative attention.

 Max gains new friends, and is forced into a protest to prevent a forest from being knocked down.

 In the end, he changes his name back to Homer Simpson.
</item 12>

<item 13>
Judge Me Tender
"Judge Me Tender" is the twenty-third episode and season finale of "The Simpsons'" twenty-first season.

 The 464th episode of the series overall, it originally aired on the Fox network in the United States on May 23, 2010.

 In the episode, Moe discovers his talent for judging in competitions and is invited to appear on the show "American Idol".

 Meanwhile, Homer drives Marge crazy when he starts spending too much time at home, and Lisa tries to comfort Santa's Little Helper.
</item 13>

<item 14>
White People Renovating Houses
"White People Renovating Houses" is the first episode in the twenty-first season of the American animated television series "South Park".

 It is the 278th episode of the series overall, and first aired on Comedy Central in the United States on September 13, 2017.
</item 14>

<item 15>
The Simpsons (season 28)
The twenty-eighth season of the animated television series "The Simpsons" began airing on Fox in the United States on September 25, 2016, and ended on May 21,
2017.

 On May 4, 2015, Fox announced that "The Simpsons" had been renewed for season 28.
</item 15>

<item 16>
Flaming Moe's
"Flaming Moe's" is the tenth episode of "The Simpsons"' third season.

 It first aired on the Fox network in the United States on November 21, 1991.

 In the episode, Homer tells Moe Szyslak of a secret alcoholic cocktail that includes cough medicine and fire that he calls "Flaming Homer".

 Moe steals the recipe from Homer, renames the drink the "Flaming Moe" and begins selling it at his tavern.

 The drink is a success and boosts business and patronage, but Homer is angry at Moe for his betrayal, and seeks revenge.
</item 16>

<item 17>
Moe Szyslak
Morris "Moe" Szyslak is a fictional character from the American animated television series "The Simpsons".

 He is voiced by Hank Azaria and first appeared in the series premiere episode "Simpsons Roasting on an Open Fire".

 Moe is the proprietor and bartender of Moe's Tavern, a Springfield bar frequented by Homer Simpson, Barney Gumble, Carl Carlson, Lenny Leonard, Sam, Larry, and
others.
</item 17>

<item 18>
The Squirt and the Whale
"The Squirt and the Whale" is the nineteenth episode of "The Simpsons" twenty-first season.

 The 460th episode of the series overall, it originally aired on the Fox network in the United States on April 25, 2010.

 In the episode, the Simpson family attempt to save a beached whale that washed up onshore, only for it to die.
</item 18>

<item 19>
Rhoda
Rhoda was an American sitcom starring Valerie Harper which aired a total of 109 half-hour episodes and one hour-long episode over five seasons from September 9,
1974 to December 9, 1978.

 The show was a spin-off of "The Mary Tyler Moore Show", in which Harper between the years 1970 and 1974 had played the role of Rhoda Morgenstern, a spunky,
weight-conscious, flamboyantly fashioned Jewish neighbor and native New Yorker in the role of Mary Richards' best friend.

 After four seasons, Rhoda left Minneapolis and returned to her original hometown of New York City.

 The series was the winner of two Golden Globes and two Emmy Awards.
</item 19>

<item 20>
The entries cover several *South Park* episodes and seasons: season 21 premiered September 13, 2017, with “White People Renovating Houses,” “Put It Down,” and
“Holiday Special” airing September 13, 20, and 27. Season 2’s “Chickenlover” follows Barbrady learning to read and investigating chicken abuse; “Conjoined Fetus
Lady” features a dodgeball trip to China and a tribute to the school nurse. “Something Wall
</item 20>
=== END ITEM id=22c3a32f5515dafe ===
