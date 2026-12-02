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

=== ITEM id=ad103d0a698f7ab1 ===
Gold sentences and facts:
Sentence 0:  The station is owned by Gray Television, as part of a duopoly with CBS affiliate KWCH-DT (channel 12); Gray also operates Univision affiliate KDCU-DT (channel 31) under a joint sales agreement with owner Entravision Communications Corporation.
  Fact 0.0: The station is owned by Gray Television.
  Fact 0.1: The station is part of a duopoly with CBS affiliate KWCH-DT (channel 12).
  Fact 0.2: Gray Television also operates Univision affiliate KDCU-DT (channel 31).
  Fact 0.3: Gray Television operates KDCU-DT under a joint sales agreement with its owner, Entravision Communications Corporation.
Sentence 1: KWCH-DT, virtual channel 12 (UHF digital channel 19), is a CBS-affiliated television station serving Wichita, Kansas, United States that is licensed to Hutchinson.
  Fact 1.0: KWCH-DT is virtual channel 12.
  Fact 1.1: KWCH-DT broadcasts on UHF digital channel 19.
  Fact 1.2: KWCH-DT is a CBS-affiliated television station.
  Fact 1.3: KWCH-DT serves Wichita, Kansas, United States.
  Fact 1.4: KWCH-DT is licensed to Hutchinson.

Retrieved items:
<item 1>
KRBT
KRBT (1340 AM) is a radio station broadcasting a sports format.

 Licensed to Eveleth, Minnesota, United States, the station serves the Iron Range area.

 The station is currently owned by Range Broadcasting, Inc., and features programming from the Red Zone Radio Network.

 Originally a stand alone music station with call letters WEVE, then a simulcast music station with WEVE-FM, the station changed it's call letters to KRBT for
"Range's Best Talk" in June of 1998 and discontinued simulcast with WEVE-FM to become a talk station.

 The format change to sports/talk was made following the death of previous owner, Lew Latto, Iron Range Broadcasting, Inc.

 President on August, 24 2011 and subsequent sale to Red Rock Radio in March 2012, and has been retained by the new owner as of July 2017, Range Broadcasting,
Inc.
</item 1>

<item 2>
KMBC-TV
KMBC-TV, virtual channel 9 (UHF digital channel 29), is the ABC-affiliated television station licensed to Kansas City, Missouri, United States and also serving
Kansas City, Kansas.

 The station is owned by the Hearst Television subsidiary of the Hearst Corporation, as part of a duopoly with CW affiliate KCWE (channel 29).

 The two stations share studio facilities located at the Winchester Business Center on Winchester Avenue and East 63rd Street (near Swope Park, off of I-435) in
southeastern Kansas City, Missouri; KMBC-TV maintains transmitter facilities located near the Blue River in eastern Kansas City.

 On cable, KMBC-TV is available on Charter Spectrum, Comcast Xfinity and Consolidated Communications channel 12, and Google Fiber and AT&T U-verse channel 9.

 There is a high definition feed provided on Spectrum digital channel 1200, Xfinity channel 812, Consolidated channel 610 and U-verse channel 1009.
</item 2>

<item 3>
KXMB-TV
KXMB-TV, channel 12, is the CBS-affiliated television station for Bismarck, North Dakota.

 It broadcasts a high definition digital signal on VHF channel 12 (or virtual channel 12.1 via PSIP) from a transmitter near St. Anthony.

 The station can also be seen on Midcontinent cable channel 11 in Bismarck-Mandan, and cable channel 12 in most other areas.

 There is a high definition feed provided on Midcontinent digital channel 611.
</item 3>

<item 4>
KHSL-TV
KHSL-TV, virtual channel 12 (UHF digital channel 43) is a CBS-affiliated television station located in Chico, California, United States, that also serves
Redding.

 The station is owned by Heartland Media as part of a duopoly with NBC affiliate KNVN (channel 24), which is owned by Maxair Media but operated by Heartland
through a local marketing agreement.

 The two stations share studios at the corner of Eaton Road and Silverbell Road on the northwest side of Chico, while its transmitter is located along Cohasset
Road in rural Butte County northwest of Paradise.
</item 4>

<item 5>
NorthWestern Corporation
NorthWestern Corporation owns NorthWestern Energy, a utility company that serves South Dakota, Nebraska, and Montana that is based in Sioux Falls.

 As of December 31, 2007, the company serves approximately 650,000 customers.

 The company's corporate headquarters are located in Sioux Falls while the headquarters for the South Dakota operations (and which was the headquarters for the
old NorthWestern Public Service Company) are in Huron, SD.
</item 5>

<item 6>
WFLD
WFLD, virtual channel 32 (UHF digital channel 31), is a Fox owned-and-operated television station licensed to Chicago, Illinois, United States.

 The station is owned by the Fox Television Stations division of 21st Century Fox, and operates as part of a television duopoly with Gary, Indiana-licensed
primary CW affiliate and secondary MyNetworkTV owned-and-operated station WPWR-TV (channel 50).

 The two stations share studio and office facilities located at Michigan Plaza on North Michigan Avenue in the Chicago Loop; WFLD's transmitter is based at the
Willis Tower on South Wacker Drive in the Loop business district.

 On cable, the station can be seen on Comcast Xfinity channel 12 in most parts of the Chicago area.
</item 6>

<item 7>
Spectrum News Rochester
Spectrum News Rochester (formerly Time Warner Cable News Rochester) is an American cable news television channel that is owned by Charter Communications through
its acquisition of Time Warner Cable in May 2016, as an affiliate of its Spectrum News slate of regional news channels.

 The channel provides 24-hour rolling news coverage focused primarily on Rochester, New York and the nearby Genesee River and Finger Lakes regions.
</item 7>

<item 8>
Spectrum News Buffalo
Spectrum News Buffalo (formerly Time Warner Cable News Buffalo) is an American cable news television channel that is owned by Charter Communications, as an
affiliate of its Spectrum News slate of regional news channels.

 The channel provides 24-hour rolling news coverage focused primarily on the Buffalo metropolitan area and Western New York.

 The channel is carried on Time Warner Cable systems throughout Western New York on channel 9; it is also carried on TWC's Rochester system on digital channel
1277.

 A modified feed of the channel, "Cable 8 News" (C8N), is available on Spectrum's Jamestown system, featuring a mix of local news content and content from
Spectrum News Buffalo.
</item 8>

<item 9>
KVKI-FM
KVKI-FM (96.5 FM) is a radio station broadcasting an adult contemporary music format.

 Licensed to Shreveport, Louisiana, United States, the station serves the Shreveport area.

 The station is currently owned by Townsquare Media.

 Its studios are shared with its other five sister stations in West Shreveport (one mile west of Shreveport Regional Airport), and the transmitter is in
Blanchard, Louisiana.

 The call letters were originally KBCL, and later became religious station KEPT, before the call letters were changed to KVKI to be similar to the call letters
of the popular KVIL radio station in Dallas, Texas.
</item 9>

<item 10>
KSCW-DT
KSCW-DT, virtual channel 33 (VHF digital channel 12), is a CW-affiliated television station licensed to Wichita, Kansas, United States.

 The station is owned by Gray Television, as part of a duopoly with CBS affiliate KWCH-DT (channel 12); Gray also operates Univision affiliate KDCU-DT (channel
31) under a joint sales agreement with owner Entravision Communications Corporation.

 KSCW and KWCH share studio facilities and KDCU's master control operations are located on East 37th Street North in northeastern Wichita; KSCW maintains
transmitter facilities located in rural northeastern Reno County (due south of Buhler).
</item 10>

<item 11>
WJXX
WJXX, virtual channel 25 (VHF digital channel 10), is an ABC-affiliated television station serving Jacksonville, Florida, United States that is licensed to
Orange Park.

 The station is owned by the Tegna Media division of Tegna, Inc., as part of a duopoly with Jacksonville-licensed NBC affiliate WTLV (channel 12) (ironically a
former ABC affiliate itself from 1980 to 1988).

 The two stations share studio facilities on East Adams Street (near EverBank Field) in downtown Jacksonville; WJXX's transmitter is located on Eve Drive in the
city's Kilarney Shores section.
</item 11>

<item 12>
KWXL-LP
KWXL-LP (98.7 FM) is a high school radio station broadcasting a variety format.

 Licensed to Tucson, Arizona, United States, the station serves the Tucson area.

 The station is currently owned by the Tucson Unified School District.

 KWXL-LP is Tucson's only high school radio station.

 It is also a news radio station for students who attend Pueblo High Magnet School.

 Students broadcasting over the radio station are enrolled in a "Writing/Reporting for Broadcasting" class with instructor Sarah Walson.

 Originally started by Douglas Potter, who retired in 2006.

 Listeners can also find FM 98.7, KWXL on iTunes.
</item 12>

<item 13>
WTLV
WTLV, virtual channel 12 (VHF digital channel 13), is an NBC-affiliated television station licensed to Jacksonville, Florida, United States.

 The station is owned by the Tegna Media division of Tegna, Inc., as part of a duopoly with Orange Park-licensed ABC affiliate WJXX (channel 25).

 The two stations share studio facilities on East Adams Street (near EverBank Field) in downtown Jacksonville; WTLV's transmitter is located on Eve Drive in the
city's Killarney Shores section.
</item 13>

<item 14>
KUSC
KUSC (91.5 MHz FM) is a listener-supported classical music radio station broadcasting from downtown Los Angeles, California, United States.

 KUSC is owned and operated by the University of Southern California, which also operates student-run Internet station KXSC (AM) and San Francisco's classical
station KDFC.

 It is the largest non-profit classical music station in the country and the only classical radio station in the Greater Los Angeles Area.

 In February 2014, public radio station KCRW of Santa Monica announced that it would buy the Santa Barbara Foundation's classical station KDB (FM) 93.7 in Santa
Barbara for $1 million.

 The transaction will allow KCRW to begin using KQSC, USC's current repeater station in Santa Barbara, as a repeater for KCRW's programming, while transferring
KUSC's classical programming from KQSC to KDB, thus perpetuating KDB's role as Santa Barbara's classical station.

 The legacy KDB call letters have been retained.
</item 14>

<item 15>
WDJT-TV
WDJT-TV, virtual channel 58 (UHF digital channel 46), is a CBS-affiliated television station licensed to Milwaukee, Wisconsin, United States.

 The station is owned by Chicago-based Weigel Broadcasting, as part of a duopoly with Racine-licensed independent station WMLW-TV (channel 49), and is also a
sister station to MeTV owned-and-operated station WBME-CD (channel 41, which is also carried via WDJT's DT2 subchannel) and Telemundo affiliate WYTU-LD (channel
63).

 All four stations share studio facilities located on South 60th Street in Milwaukee (near West Allis); WDJT's transmitter is located in Milwaukee's Lincoln
Park (next to the transmitter belonging to ABC affiliate WISN-TV, channel 12).
</item 15>

<item 16>
KQIP-LP
KQIP-LP (107.1 FM) is a radio station licensed to Chico, California, United States, the station serves the Chico area.

 The station is currently owned by Calvary Chapel of Chico.

 KQIP 107.1 FM is a low power FM radio station in Chico, California however it also broadcasts online.

 The radio station airs Bible studies from several Calvary Chapel pastors, as well as a small selection of Christian music.

 The radio station also airs Pastor Sam Allen from Calvary Chapel Chico on The Calvary Road Radio Broadcast, a weekday radio program.

 Listen Live at: http://ccchico.com/KQIP
</item 16>

<item 17>
KLIK
In the 1970s and early 1980s KLIK was known as the Live 95 as its broadcasts were all programmed by live deejays, talk hosts and newscasters rather than by a
satellite or automation system.

 KLIK once operated with an FM sister station in the 1970s and 1980s known was KJFF 106.9 FM a 100,000 watt semi-automated easy listening music station with a
large regional coverage signal.

 In the early 1980s KLIK and KJFF-FM together were sold by the local Jefferson City operators to a regional group broadcaster, and newspaper publisher, Brill
Media.

 In about 1982, KJFF-FM 106.9 FM became an adult contemporary music station, initially with a satellite delivered music format, and easy listening music was
phased out along with the KJFF call letters which were replaced by the new FM call signs of KTXY.

 KLIK 950 AM transitioned over from AC/Contemporary music at about the same time to a 24-hour-a-day live country/western format known as 95 Country.
</item 17>

<item 18>
KLIK
KLIK (1240 AM), branding as Newstalk 1240, is a radio station broadcasting a News Talk Information format.

 Licensed to Jefferson City, Missouri, United States, the station serves the Columbia, Missouri area.

 The station is currently owned by Cumulus Media and features programing from ABC Radio and Westwood One.

 KLIK also operates a local news operation with sister station KFRU (1400 AM in Columbia, Missouri).

 From 1954 until September 8, 1999, KLIK was located at 950 AM, transmitting with a daytime power of 5000 watts and a nighttime power of 500 watts (directional)
from a four tower array about 3.2 miles south of Jefferson City.

 Early owners of KLIK broadcast a varied format of news and talk programs including music programs of middle of the road, top 40, adult contemporary and country
music as 95 KLIK.

 For many years, KLIK and KJFF as the two largest regional radio stations (the most powerful AM and FM station in the region) dominated radio listenership in
cumulative market share in the Columbia-Jeff City Market of Central Missouri.
</item 18>

<item 19>
KWCH-DT
KWCH-DT, virtual channel 12 (UHF digital channel 19), is a CBS-affiliated television station serving Wichita, Kansas, United States that is licensed to
Hutchinson.

 The station is owned by Gray Television, as part of a duopoly with CW affiliate KSCW-DT (channel 33); Gray also operates Univision affiliate KDCU-DT (channel
31) under a joint sales agreement with owner Entravision Communications Corporation.

 KWCH and KSCW share studio facilities and KDCU's master control operations are located on 37th Street in northeast Wichita; KWCH maintains transmitter
facilities located in rural northeastern Reno County (south-southeast of Buhler).
</item 19>

<item 20>
KDCU-DT
KDCU-DT, virtual and UHF digital channel 31, is a Univision-affiliated television station serving Wichita, Kansas, United States that is licensed to Derby.

 The station is owned by the Entravision Communications Corporation; Gray Television, which owns CBS affiliate KWCH-DT (channel 12) and CW affiliate KSCW-DT
(channel 33), operates KDCU under a joint sales agreement.

 KDCU's offices and master control operations are based at KWCH and KSCW's joint studio facilities on 37th Street in northeast Wichita; KDCU maintains
transmitter facilities located in rural northwestern Sedgwick County (northeast of Colwich).

 On cable, the station is available in standard definition on Cox Communications channel 15 and AT&T U-verse channel 31, and in high definition on Cox digital
channel 2015 and U-verse channel 1031.
</item 20>
=== END ITEM id=ad103d0a698f7ab1 ===

=== ITEM id=6aeec6fe2460508e ===
Gold sentences and facts:
Sentence 0: The film was directed by Robert Mulligan , and starred Gary Grimes as Hermie , Jerry Houser as his best friend Oscy , Oliver Conant as their nerdy young friend Benjie , Jennifer O'Neill as Hermie 's mysterious love interest , and Katherine Allentuck and Christopher Norris as a pair of girls whom Hermie and Oscy attempt to seduce . Mulligan also has an uncredited role as the voice of the adult Hermie . Maureen Stapleton ( Allentuck 's real - life mother ) also appears in a small , uncredited voice role ( calling after Hermie as he leaves the house in an early scene , and after he enters his room in a later scene ) .
  Fact 0.0: Robert Mulligan directed the film.
  Fact 0.1: Gary Grimes starred as Hermie.
  Fact 0.2: Jerry Houser starred as Hermie's best friend Oscy.
  Fact 0.3: Oliver Conant played Benjie, a nerdy young friend of Hermie and Oscy.
  Fact 0.4: Jennifer O'Neill played Hermie's mysterious love interest.
  Fact 0.5: Katherine Allentuck and Christopher Norris played a pair of girls whom Hermie and Oscy attempt to seduce.
  Fact 0.6: Robert Mulligan has an uncredited role as the voice of the adult Hermie.
  Fact 0.7: Maureen Stapleton is Katherine Allentuck's real-life mother.
  Fact 0.8: Maureen Stapleton has a small, uncredited voice role.
  Fact 0.9: Maureen Stapleton's voice calls after Hermie as he leaves the house in an early scene.
  Fact 0.10: Maureen Stapleton's voice calls after Hermie as he enters his room in a later scene.
Sentence 1: Summer of ' 42 Theatrical release poster Directed by Robert Mulligan Produced by Richard A. Roth Written by Herman Raucher Starring Jennifer O'Neill Gary Grimes Jerry Houser Oliver Conant Narrated by Robert Mulligan Music by Michel Legrand Cinematography Robert Surtees Edited by Folmar Blangsted Distributed by Warner Bros. Pictures Release date April 18 , 1971 ( 1971 - 04 - 18 ) Running time 104 minutes Country United States Language English Budget $1 million Box office $32,063,634
  Fact 1.0: Summer of '42 has a theatrical release poster.
  Fact 1.1: Summer of '42 was directed by Robert Mulligan.
  Fact 1.2: Summer of '42 was produced by Richard A. Roth.
  Fact 1.3: Summer of '42 was written by Herman Raucher.
  Fact 1.4: Summer of '42 starred Jennifer O'Neill, Gary Grimes, Jerry Houser and Oliver Conant.
  Fact 1.5: Summer of '42 was narrated by Robert Mulligan.
  Fact 1.6: Summer of '42 had music by Michel Legrand.
  Fact 1.7: Summer of '42 had cinematography by Robert Surtees.
  Fact 1.8: Summer of '42 was edited by Folmar Blangsted.
  Fact 1.9: Summer of '42 was distributed by Warner Bros. Pictures.
  Fact 1.10: Summer of '42 was released on April 18, 1971.
  Fact 1.11: Summer of '42 has a running time of 104 minutes.
  Fact 1.12: Summer of '42 is a United States production.
  Fact 1.13: Summer of '42 is in English.
  Fact 1.14: Summer of '42 had a budget of $1 million.
  Fact 1.15: Summer of '42 had a box office of $32,063,634.

Retrieved items:
<item 1>
Summer of '42
The film met with poor critical reviews ; the only three reviews available at Rotten Tomatoes are resoundingly negative , with Channel 4 calling it `` a big
disappointment , '' and The New York Times stating `` The only things worth attention in ' Class of ' 44 are the period details , '' and `` ' Class of ' 44 '
seems less like a movie than 95 minutes of animated wallpaper . '' Soundtrack ( edit ) Summer of ' 42 : Original Motion Picture Score Soundtrack album by Michel
Legrand Released 1971 Label Warner Bros. Records The film 's soundtrack consists almost entirely of compositions by Michel Legrand , many of which are variants
upon `` The Summer Knows '' , the film 's theme . Lyrics are by Marilyn and Alan Bergman . Because the complete score runs just under 17 minutes , only the
first and eighth tracks on the album are from Summer of ' 42 ; the rest of the music is taken from Legrand 's score for 1969 's The Picasso Summer . In addition
to Legrand 's scoring , the film also features the song `` Hold Tight '' by The Andrews Sisters and the theme from Now , Voyager .
</item 1>

<item 2>
Summer of '42
The 1973 song `` Summer ( The First Time ) '' by Bobby Goldsboro has almost exactly the same subject and apparent setting , although there is no direct credited
link . Bryan Adams has , however , credited the film as being a partial inspiration for his 1985 hit `` Summer of ' 69 '' . Garth Brooks ' 1993 hit `` That
Summer '' features a similar story of a coming - of - age male in a romance with an older female . Film and television ( edit ) In Stanley Kubrick 's 1980 film
version of Stephen King 's The Shining , Wendy ( Shelley Duvall ) is shown watching Summer of ' 42 on television ( a brief clip of the scene featuring Hermie
helping Dorothy bring her groceries in the house is playing on the television in the background during the scene ) . An episode of the 1970s sitcom Happy Days
was loosely based upon Summer of ' 42 , with Richie Cunningham befriending a Korean War widow . The film 's title formed the basis of a Season 7 episode of The
Simpsons , `` Summer of 4 Ft. 2 '' .
</item 2>

<item 3>
*Summer of ’42* was a major pop-culture phenomenon in the early 1970s, but its novelization went out of print and faded from view. A 2001 Broadway adaptation
revived interest, leading Barnes & Noble to acquire the book’s publishing rights. The film begins with photographs and melancholic music framing middle-aged
Herman Raucher’s memories of 1942, then flashes back to 15-year-old Hermie spending a beach day with friends Oscy and Benjie.
</item 3>

<item 4>
Summer of '42
2 '' . On the Happy Days 30th Anniversary Show it was actually a Drama called New Family In Town based on Summer Of ' 42 which was one of the most popular
Movies at that time . Remakes ( edit ) In the years since the film 's release , Warner Bros. has attempted to buy back Raucher 's ten percent of the film as
well as his rights to the story so it could be remade ; Raucher has consistently declined . The 1988 film Stealing Home has numerous similarities to both Summer
of ' 42 and Class of ' 44 , with several incidents ( most notably a subplot dealing with the premature death of the protagonist 's father and the protagonist 's
response to it ) appearing to have been directly lifted from Raucher 's own life ; Jennifer O'Neill stated in 2002 she believes `` Home '' was an attempted
remake of `` Summer '' . Off - Broadway musical ( edit ) In 2001 , Raucher consented to the film being made into an off Broadway musical play .
</item 4>

<item 5>
Most material concerns *Summer of ’42* (1971), Robert Mulligan’s film based on Herman Raucher’s Nantucket memoirs. It follows teenage Hermie’s unrequited love
for Dorothy, whose husband is at war. Made for about $1 million, it grossed over $32 million and earned major award nominations; Michel Legrand won an Oscar and
BAFTA for the score, whose theme “The Summer Knows” became a standard. Raucher’s bestselling novelization
</item 5>

<item 6>
Summer of '42
Archived from the original on January 29 , 2009 . Jump up ^ Jennifer O'Neill in 2002 tv-now.com Retrieved August 11 , 2006 Archived August 29 , 2006 , at the
Wayback Machine . Jump up ^ Theatermania.com , Starry , Starry Morning : Charles Nelson 's Casts and Forecasts . Retrieved September 3 , 2007 Jump up ^ Summer
of ' 42 Plus Twenty usatoday.com . Retrieved July 6 , 2006 . External links ( edit ) www.hermanraucher.com Summer of ' 42 on IMDb Summer of ' 42 at the TCM
Movie Database Summer of ' 42 by Andy Williamson -- The Wordslinger dated April 14 ,
</item 6>

<item 7>
*Summer of ’42* was both a commercial and critical success. Screenwriter Herman Raucher said his 10% share of gross, plus book royalties, continued to pay his
bills. The film received more than a dozen award nominations, including two Golden Globe and five Oscar nominations, and won the 1972 Oscar and 1971 BAFTA for
Michel Legrand’s music. Stanley Kubrick was a fan and featured it on a television in *The Shining*.
</item 7>

<item 8>
Robert Mulligan directed *Summer of ’42*, starring Gary Grimes as Hermie, Jerry Houser as Oscy, Oliver Conant as Benjie, and Jennifer O’Neill as Dorothy,
Hermie’s mysterious love interest. Herman Raucher wrote the screenplay in the 1950s; Mulligan later persuaded Warner Bros. to produce it for about $1 million,
with Raucher paid a share of the gross. Raucher’s novelization appeared before the film and became a bestseller
</item 8>

<item 9>
Summer of '42
The film is recognized by American Film Institute in these lists : 2002 : AFI 's 100 Years ... 100 Passions -- Nominated 2005 : AFI 's 100 Years of Film Scores
-- Nominated Sequel ( edit ) In 1973 , the film was followed by Class of ' 44 , a slice - of - life film made up of vignettes about Herman Raucher and Oscar
Seltzer 's experiences in college . Class of ' 44 involves the boys facing army service in the last year of World War II . The only crew member from Summer of '
42 to return to the project was Raucher himself , who wrote the script ; a new director and composer were brought in to replace Mulligan and Legrand . Of the
principal four cast members of Summer of ' 42 , only Jerry Houser and Gary Grimes returned for prominent roles , with Oliver Conant making two brief appearances
totaling less than two minutes of screen time . Jennifer O'Neill did not appear in the film at all , nor was the character of Dorothy mentioned . The film is
noted for featuring a young , slim John Candy briefly appearing in his first film role .
</item 9>

<item 10>
Summer of '42
Summer of ' 42 - wikipedia Summer of ' 42 Jump to : navigation , search Summer of ' 42 Theatrical release poster Directed by Robert Mulligan Produced by Richard
A. Roth Written by Herman Raucher Starring Jennifer O'Neill Gary Grimes Jerry Houser Oliver Conant Narrated by Robert Mulligan Music by Michel Legrand
Cinematography Robert Surtees Edited by Folmar Blangsted Distributed by Warner Bros. Pictures Release date April 18 , 1971 ( 1971 - 04 - 18 ) Running time 104
minutes Country United States Language English Budget $1 million Box office $32,063,634 Summer of ' 42 is a 1971 American coming - of - age comedy - drama film
based on the memoirs of screenwriter Herman Raucher . It tells the story of how Raucher , in his early teens on his 1942 summer vacation on Nantucket Island (
off the coast of Cape Cod ) , embarks on a one - sided romance with a young woman , Dorothy , whose husband had gone off to fight in World War II .
</item 10>

<item 11>
Summer of '42
wikipedia.org/w/index.php?title=Summer_of_%2742&oldid=803913855 '' Categories : 1971 films English - language films 1970s comedy - drama films 1970s coming - of
- age films 1970s teen films American biographical films American comedy - drama films American coming - of - age films American films Film scores by Michel
Legrand Films about vacationing Films about virginity Films directed by Robert Mulligan Films set in 1942 Films set in Massachusetts Films set on beaches Films
set on islands Films set on the home front during World War II Films that won the Best Original Score Academy Award Nantucket , Massachusetts Warner Bros.
</item 11>

<item 12>
Summer of '42
Alternate sequel ( edit ) In 2002 , O'Neill claimed to have obtained the rights to make a sequel to Summer of ' 42 , based on a short story she wrote , which
took place in an alternate reality where Herman Raucher had a son and divorced his wife , went back to Nantucket in 1962 with a still - living Oscar Seltzer ,
and encountered Dorothy again and married her . As of 2017 , this project -- which O'Neill had hoped to produce with Lifetime television -- has not been
realized , and it is unknown whether O'Neill is still attempting to get it produced , or if Raucher consented to its production . See also ( edit ) List of
American films of 1971 References ( edit ) Jump up ^ `` SUMMER OF ' 42 ( X ) '' . British Board of Film Classification . 1971 - 04 - 15 . Retrieved 2013 - 02 -
06 . Jump up ^ `` Summer of ' 42 , Box Office Information '' . The Numbers . Retrieved January 12 , 2012 . ^ Jump up to : Park , Louis Hillary ( May 2002 ) .
</item 12>

<item 13>
*Summer of ’42* is a 1971 American coming-of-age comedy-drama directed by Robert Mulligan, based on screenwriter Herman Raucher’s memoirs. Set during a 1942
summer on Nantucket, it follows a teenage boy’s unrequited feelings for Dorothy, a young woman whose husband is away fighting in World War II. Starring Jennifer
O’Neill, Gary Grimes, Jerry Houser, and Oliver Conant, the film earned about $32 million
</item 13>

<item 14>
Summer of '42
Retrieved September 3 , 2010 . Jump up ^ Internet Movie Database : Summer of ' 42 Business Data IMDb.com Retrieved July 3 , 2006 . Jump up ^ `` Summer of ' 42 (
1971 ) -- Misc Notes '' . TCM.com . Retrieved February 8 , 2012 . Jump up ^ `` AFI 's 100 Years ... 100 Passions Nominees '' ( PDF ) . Retrieved August 20 ,
2016 . Jump up ^ `` AFI 's 100 Years of Film Scores Nominees '' ( PDF ) . Retrieved August 20 , 2016 .
</item 14>

<item 15>
Summer of '42
2008 ( hide ) Films directed by Robert Mulligan Fear Strikes Out ( 1957 ) The Rat Race ( 1960 ) The Great Impostor ( 1961 ) Come September ( 1961 ) The Spiral
Road ( 1962 ) To Kill a Mockingbird ( 1962 ) Love with the Proper Stranger ( 1963 ) Baby the Rain Must Fall ( 1965 ) Inside Daisy Clover ( 1965 ) Up the Down
Staircase ( 1967 ) The Stalking Moon ( 1968 ) The Pursuit of Happiness ( 1971 ) Summer of ' 42 ( 1971 ) The Other ( 1972 ) The Nickel Ride ( 1974 )
Bloodbrothers ( 1978 ) Same Time , Next Year ( 1978 ) Kiss Me Goodbye ( 1982 ) Clara 's Heart ( 1988 ) The Man in the Moon ( 1991 ) Retrieved from ``
https://en.wikipedia.org/w/index.
</item 15>

<item 16>
Summer of '42
Though a pop culture phenomenon in the first half of the 1970s , the novelization went out of print and slipped into obscurity throughout the next two decades
until a Broadway adaptation in 2001 brought it back into the public light and prompted Barnes & Noble to acquire the publishing rights to the book . Contents (
hide ) 1 Plot 2 Cast 3 Production 4 Factual basis 5 Reception and awards 6 Sequel 7 Soundtrack 8 Cultural impact 8.1 Music 8.2 Film and television 8.3 Remakes
8.4 Off - Broadway musical 8.5 Alternate sequel 9 See also 10 References 11 External links Plot ( edit ) The film opens with a series of still photographs
appearing over melancholic music , representing the abstract memories of the unseen Herman Raucher , now a middle - aged man . We then hear Raucher recalling
the summer he spent on the island in 1942 . The film flashes back to a day that then 15 - year - old `` Hermie '' and his friends -- jock Oscy and introverted
nerd Benjie -- spent playing on the beach .
</item 16>

<item 17>
Summer of '42
On this point , Raucher said in May 2002 that his ten percent of the gross , in addition to royalties from book sales , `` has paid bills ever since . '' As
well as being a commercial success , Summer of ' 42 also received rave critical reviews . It went on to be nominated for over a dozen awards , including Golden
Globe Awards for `` Best Motion Picture -- Drama '' and `` Best Director '' , and five Academy Award nominations for Best Original Music Score , Best
Cinematography , Best Editing , Best Writing - Story and Best Screenplay . Ultimately , the film won two awards : the 1972 44th Academy Awards Oscar for
Original Dramatic Score , and the 1971 BAFTA Anthony Asquith Award for Film Music , both to Michel Legrand . It counted among its fans Stanley Kubrick , who had
the film play on a television in a scene in The Shining .
</item 17>

<item 18>
*Summer of ’42* debuted on the Billboard 200 on September 11, 1971, and peaked at No. 52 on November 20. Its 13-track original score runs 35:44. In 2014,
Intrada issued the complete score alongside *The Picasso Summer* in a limited two-disc set. Legrand’s theme, “The Summer Knows,” became a pop standard, recorded
by artists including Frank Sinatra, Barbra Streisand, Tony Bennett
</item 18>

<item 19>
Summer of '42
On the Billboard 200 , it debuted on 9 / 11 / 1971 and peaked at # 52 on 11 / 20 / 1971 . Summer of ' 42 : Original Motion Picture Score No . Title Length 1 .
`` Summer of ' 42 ( Main Theme ) '' 3 : 51 2 . `` Summer Song '' 4 : 21 3 . `` The Bacchanal '' 1 : 48 4 . `` Lonely Two '' 2 : 04 5 . `` The Danger '' 2 : 13 6
. `` Montage : But Not Picasso / Full Awakening '' 3 : 32 7 . `` High I.Q '' 2 : 11 8 . `` The Summer Knows '' 1 : 47 9 . `` The Entrance to Reality '' 3 : 04
10 . `` La Guerre '' 3 : 15 11 . `` Los Manos de Muerto '' 3 : 29 12 . `` Awakening Awareness '' 2 : 26 13 .
</item 19>

<item 20>
Summer of '42
Cast ( edit ) Jennifer O'Neill as Dorothy Gary Grimes as Hermie Jerry Houser as Oscy Oliver Conant as Benjie Katherine Allentuck as Aggie Christopher Norris as
Miriam Lou Frizzell as Druggist Robert Mulligan ( uncredited voice ) as Narrator / Older Herman Raucher Walter Scott ( uncredited ) as Dorothy 's husband
Maureen Stapleton ( uncredited voice ) as Hermie 's Mother Production ( edit ) Herman Raucher wrote the film script in the 1950s during his tenure as a
television writer , but `` could n't give it away . '' In the 1960s , he met Robert Mulligan , best known for directing To Kill a Mockingbird . Raucher showed
Mulligan the script , and Mulligan took it to Warner Bros. , where Mulligan argued the film could be shot for the relatively low price of $1 million , and
Warner approved it . They had so little faith in the film becoming a box - office success , though , they shied from paying Raucher outright for the script ,
instead promising him ten percent of the gross . When casting for the role of Dorothy , Warner Bros.
</item 20>
=== END ITEM id=6aeec6fe2460508e ===

=== ITEM id=f445a2152853bcc4 ===
Gold sentences and facts:
Sentence 0: The Cylinder 's text has traditionally been seen by biblical scholars as corroborative evidence of Cyrus ' policy of the repatriation of the Jewish people following their Babylonian captivity ( an act that the Book of Ezra attributes to Cyrus ) , as the text refers to the restoration of cult sanctuaries and repatriation of deported peoples . This interpretation has been disputed , as the text identifies only Mesopotamian sanctuaries , and makes no mention of Jews , Jerusalem , or Judea . The Cylinder has also been referred to by Mohammad Reza Pahlavi , the last Shah of Iran as the first declaration of universal human rights , a view rejected by some historians as anachronistic and a misunderstanding of the Cylinder 's generic nature as a typical statement made by a new monarch at the beginning of his reign . Neil MacGregor , Director of the British Museum , has stated that the cylinder was `` the first attempt we know about running a society , a state with different nationalities and faiths -- a new kind of statecraft . '' It was adopted as a national symbol of Iran by the Imperial State which put it on display in Tehran in 1971 to commemorate 2,500 year celebration of the Persian Empire . On October 14 , the Mohammad Reza Shah 's sister , Princess Ashraf Pahlavi , presented the United Nations Secretary General U Thant with a replica of the Cylinder . The princess asserted that `` the heritage of Cyrus was the heritage of human understanding , tolerance , courage , compassion and , above all , human liberty '' .
  Fact 0.0: The Cylinder's text has traditionally been seen by biblical scholars as corroborative evidence of Cyrus' policy of repatriating the Jewish people after their Babylonian captivity.
  Fact 0.1: The Book of Ezra attributes the repatriation of the Jewish people after their Babylonian captivity to Cyrus.
  Fact 0.2: The Cylinder's text refers to the restoration of cult sanctuaries.
  Fact 0.3: The Cylinder's text refers to the repatriation of deported peoples.
  Fact 0.4: The interpretation of the Cylinder's text as evidence of Cyrus' repatriation policy has been disputed.
  Fact 0.5: The Cylinder's text identifies only Mesopotamian sanctuaries.
  Fact 0.6: The Cylinder's text makes no mention of Jews, Jerusalem, or Judea.
  Fact 0.7: Mohammad Reza Pahlavi, the last Shah of Iran, referred to the Cylinder as the first declaration of universal human rights.
  Fact 0.8: Some historians reject the view that the Cylinder is the first declaration of universal human rights.
  Fact 0.9: Some historians consider the view that the Cylinder is the first declaration of universal human rights anachronistic.
  Fact 0.10: Some historians consider the view that the Cylinder is the first declaration of universal human rights a misunderstanding of the Cylinder's generic nature.
  Fact 0.11: The Cylinder is a typical statement made by a new monarch at the beginning of his reign.
  Fact 0.12: Neil MacGregor, Director of the British Museum, has stated that the Cylinder was "the first attempt we know about running a society, a state with different nationalities and faiths -- a new kind of statecraft."
  Fact 0.13: The Imperial State of Iran adopted the Cylinder as a national symbol of Iran.
  Fact 0.14: The Imperial State put the Cylinder on display in Tehran in 1971.
  Fact 0.15: The 1971 display in Tehran commemorated the 2,500 year celebration of the Persian Empire.
  Fact 0.16: On October 14, Princess Ashraf Pahlavi, the sister of Mohammad Reza Shah, presented United Nations Secretary General U Thant with a replica of the Cylinder.
  Fact 0.17: Princess Ashraf Pahlavi asserted that "the heritage of Cyrus was the heritage of human understanding, tolerance, courage, compassion and, above all, human liberty."

Retrieved items:
<item 1>
United States Bill of Rights
Bordewich , Fergus M. The First Congress : How James Madison , George Washington , and a Group of Extraordinary Men Invented the Government ( 2016 ) on 1789 --
1791 . Cogan , Neil H. ( 2015 ) . The Complete Bill of Rights : The Drafts , Debates , Sources , and Origins . Second edition . New York : Oxford University
Press . Schwartz , Bernard ( 1992 ) . The great rights of mankind : a history of the American Bill of Rights . Rowman & Littlefield . ISBN 978 - 0 - 945612 - 28
- 5 -- via Google Books . Smith , Rich ( 2007 ) . The Bill of Rights : Defining Our Freedoms . ABDO . ISBN 978 - 1 - 59928 - 913 - 7 -- via Google Books . Stair
, Nancy L. ( 2003 ) . The Bill of Rights : a primary source investigation into the first ten amendments of the Constitution . The Rosen Publishing Group . p. 53
.
</item 1>

<item 2>
This passage is a collection of citations on the U.S. Bill of Rights, drawing on Beeman, Maier, Labunski, Brookhiser, Ellis, and Levy. It highlights James
Madison’s 1789 amendments, largely based on state constitutions and ratifying-convention proposals—especially Virginia’s Declaration of Rights—and points to
sources on his June 8 speech and the First Congress’s consideration of amendments.
</item 2>

<item 3>
The United States Bill of Rights comprises the first ten amendments to the Constitution. Drafted by James Madison, it was created on September 25, 1789, and
ratified on December 15, 1791, following contentious debates over the Constitution’s ratification.
</item 3>

<item 4>
United States Bill of Rights
`` American Indians and the Constitution '' . Encyclopedia of the American Constitution . -- via HighBeam Research ( subscription required ) . Retrieved July 16
, 2013 . Jump up ^ `` Primary Documents in American History '' , Library of Congress ^ Jump up to : Jeffrey Jowell and Jonathan Cooper ( 2002 ) . Understanding
Human Rights Principles . Oxford and Portland , Oregon : Hart Publishing . p. 180 . ISBN 9781847313157 . Retrieved 16 March 2017 . ^ Jump up to : Loveland , Ian
( 2002 ) . `` Chapter 18 -- Human Rights I : Traditional Perspectives '' . Constitutional Law , Administrative Law , and Human Rights : A Critical Introduction
( Seventh ed . ) . London : Oxford University Press . p. 559 . ISBN 9780198709039 . Retrieved 16 March 2017 . ^ Jump up to : Jayawickrama , Nihal ( 2002 ) . The
Judicial Application of Human Rights Law : National , Regional and International Jurisprudence . Cambridge : Cambridge University Press . p.
</item 4>

<item 5>
Fundamental rights in India
A notable development during that period having significant effect on the Indian constitution took place on 10 December 1948 when the United Nations General
Assembly adopted the Universal Declaration of Human Rights and called upon all member states to adopt these rights in their respective constitutions . The
fundamental rights were included in the First Draft Constitution ( February 1948 ) , the Second Draft Constitution ( 17 October 1948 ) and final Third Draft
Constitution ( 26 November 1949 ) , prepared by the Drafting Committee . Significance and characteristics ( edit ) The fundamental rights were included in the
constitution because they were considered essential for the development of the personality of every individual and to preserve human dignity . The writers of
the constitution regarded democracy of no avail if civil liberties , like freedom of speech and religion were not recognised and protected by the State .
According to them , `` democracy '' is , in essence , a government by opinion and therefore , the means of formulating public opinion should be secured to the
people of a democratic nation . For this purpose , the constitution guaranteed to all the citizens of India the freedom of speech and expression and various
other freedoms in the form of the fundamental rights .
</item 5>

<item 6>
John Locke’s *Two Treatises of Government*, published anonymously in 1689 (dated 1690), defended the Glorious Revolution and challenged divine-right monarchy.
The First Treatise refutes Robert Filmer’s patriarchal theory; the Second presents government as founded on consent and tasked with protecting natural
rights—life, liberty, and property. People may resist or replace governments that violate those rights. The work later influenced liberal and revolutionary
politics, including American debates, though scholars dispute its historical impact and
</item 6>

<item 7>
United States Bill of Rights
Several sought to protect individual personal rights by limiting various Constitutional powers of Congress . Like Washington , Madison urged Congress to keep
the revision to the Constitution `` a moderate one '' , limited to protecting individual rights . Madison was deeply read in the history of government and used
a range of sources in composing the amendments . The English Magna Carta of 1215 inspired the right to petition and to trial by jury , for example , while the
English Bill of Rights of 1689 provided an early precedent for the right to keep and bear arms ( although this applied only to Protestants ) and prohibited
cruel and unusual punishment . The greatest influence on Madison 's text , however , was existing state constitutions . Many of his amendments , including his
proposed new preamble , were based on the Virginia Declaration of Rights drafted by Anti-Federalist George Mason in 1776 . To reduce future opposition to
ratification , Madison also looked for recommendations shared by many states . He did provide one , however , that no state had requested : `` No state shall
violate the equal rights of conscience , or the freedom of the press , or the trial by jury in criminal cases . ''
</item 7>

<item 8>
United States Bill of Rights
Constitution , and crafted to address the objections raised by Anti-Federalists , the Bill of Rights amendments add to the Constitution specific guarantees of
personal freedoms and rights , clear limitations on the government 's power in judicial and other proceedings , and explicit declarations that all powers not
specifically delegated to Congress by the Constitution are reserved for the states or the people . The concepts codified in these amendments are built upon
those found in several earlier documents , including the Virginia Declaration of Rights and the English Bill of Rights , along with earlier documents such as
Magna Carta ( 1215 ) . In practice , the amendments had little impact on judgments by the courts for the first 150 years after ratification . On June 8 , 1789 ,
Representative James Madison introduced nine amendments to the Constitution in the House of Representatives . Among his recommendations Madison proposed opening
up the Constitution and inserting specific rights limiting the power of Congress in Article One , Section 9 . Seven of these limitations would become part of
the ten ratified Bill of Rights amendments .
</item 8>

<item 9>
The passage is a list of references concerning the U.S. Bill of Rights, American Indians and the Constitution, and human-rights principles and law. It cites the
Library of Congress, HighBeam Research, and works by Jeffrey Jowell, Jonathan Cooper, Ian Loveland, and Nihal Jayawickrama.
</item 9>

<item 10>
The sources cover the origins, drafting, debates, and historical significance of the U.S. Bill of Rights and the First Congress (1789–1791). They include works
by Fergus M. Bordewich (2016), Neil H. Cogan (2015), Bernard Schwartz (1992), Rich Smith (2007), and Nancy L. Stair (2003).
</item 10>

<item 11>
Two Treatises of Government
It is evident that all human beings -- as creatures belonging to the same species and rank and born indiscriminately with all the same natural advantages and
faculties -- are equal amongst themselves . They have no relationship of subordination or subjection unless God ( the lord and master of them all ) had clearly
set one person above another and conferred on him an undoubted right to dominion and sovereignty . The work of Thomas Hobbes made theories based upon a state of
nature popular in 17th - century England , even as most of those who employed such arguments were deeply troubled by his absolutist conclusions . Locke 's state
of nature can be seen in light of this tradition . There is not and never has been any divinely ordained monarch over the entire world , Locke argues . However
, the fact that the natural state of humanity is without an institutionalized government does not mean it is lawless . Human beings are still subject to the
laws of God and nature . In contrast to Hobbes , who posited the state of nature as a hypothetical possibility , Locke takes great pains to show that such a
state did indeed exist .
</item 11>

<item 12>
United States Bill of Rights
In an FBI sting operation , it was recovered in 2003 . The copy retained by the First Congress has been on display ( along with the Constitution and the
Declaration of Independence ) in the Rotunda for the Charters of Freedom room at the National Archives Building in Washington , D.C. since December 13 , 1952 .
After fifty years on display , signs of deterioration in the casing were noted , while the documents themselves appeared to be well preserved . Accordingly ,
the casing was updated and the Rotunda rededicated on September 17 , 2003 . In his dedicatory remarks , President George W. Bush stated , `` The true ( American
) revolution was not to defy one earthly power , but to declare principles that stand above every earthly power -- the equality of each person before God , and
the responsibility of government to secure the rights of all . '' In 1941 , President Franklin D. Roosevelt declared December 15 to be Bill of Rights Day ,
commemorating the 150th anniversary of the ratification of the Bill of Rights .
</item 12>

<item 13>
Cyrus Cylinder
Pahlavi Iranian government 's view ( edit ) Cyrus Cylinder at the center of the official emblem of 2,500 year celebration of the Persian Empire at Pahlavi
Iranian imperial era The Cyrus Cylinder was dubbed the `` first declaration of human rights '' by the pre-Revolution Iranian government , a reading prominently
advanced by Shah Mohammed Reza Pahlavi , in a 1967 book , The White Revolution of Iran . The Shah identified Cyrus as a key figure in government ideology and
associated his government with the Achaemenids . He wrote that `` the history of our empire began with the famous declaration of Cyrus , which , for its
advocacy of humane principles , justice and liberty , must be considered one of the most remarkable documents in the history of mankind . '' The Shah described
Cyrus as the first ruler in history to give his subjects `` freedom of opinion and other basic rights '' . In 1968 , the Shah opened the first United Nations
Conference on Human Rights in Tehran by saying that the Cyrus Cylinder was the precursor to the modern Universal Declaration of Human Rights .
</item 13>

<item 14>
Cyrus Cylinder
The Cylinder has also been referred to by Mohammad Reza Pahlavi , the last Shah of Iran as the first declaration of universal human rights , a view rejected by
some historians as anachronistic and a misunderstanding of the Cylinder 's generic nature as a typical statement made by a new monarch at the beginning of his
reign . Neil MacGregor , Director of the British Museum , has stated that the cylinder was `` the first attempt we know about running a society , a state with
different nationalities and faiths -- a new kind of statecraft . '' It was adopted as a national symbol of Iran by the Imperial State which put it on display in
Tehran in 1971 to commemorate 2,500 year celebration of the Persian Empire . On October 14 , the Mohammad Reza Shah 's sister , Princess Ashraf Pahlavi ,
presented the United Nations Secretary General U Thant with a replica of the Cylinder . The princess asserted that `` the heritage of Cyrus was the heritage of
human understanding , tolerance , courage , compassion and , above all , human liberty '' .
</item 14>

<item 15>
Fundamental rights in India
They are covered in Part III ( Articles 12 to 35 ) of Indian constitution . Contents ( hide ) 1 Genesis 2 Significance and characteristics 3 Right to equality 4
Right to freedom 5 Right against exploitation 6 Right to freedom of religion 7 Right to life 8 Cultural and Educational rights 9 Right to constitutional
remedies 10 Right to Privacy 11 Critical analysis 12 Amendments 13 Fundamental rights not sacrosanct 13.1 Validity of Article 31B 13.2 Amendment to Article 31C
13.3 Right to property 13.4 Right to education 14 See also 15 References 16 Footnotes Genesis ( edit ) The development of constitutionally guaranteed
fundamental human rights in India was inspired by historical examples such as England 's Bill of Rights ( 1689 ) , the United States Bill of Rights ( approved
on 17 September 1787 , final ratification on 15 December 1791 ) and France 's Declaration of the Rights of Man ( created during the revolution of 1789 , and
ratified on 26 August 1789 ) .
</item 15>

<item 16>
India’s Fundamental Rights are enshrined in Part III (Articles 12–35) of the Constitution. Inspired by England’s Bill of Rights, the US Bill of Rights, France’s
Declaration of the Rights of Man, and the 1948 Universal Declaration of Human Rights, they appeared in successive constitutional drafts and were adopted in
1949. They protect human dignity, individual development, democracy, and civil liberties, including equality, freedoms, protection from exploitation, religious
freedom, cultural and educational rights
</item 16>

<item 17>
The Bill of Rights was designed partly to answer Anti-Federalist concerns, guaranteeing personal freedoms, limiting federal powers, and reserving undelegated
powers to states or the people. Its principles drew on earlier documents, including the Virginia and English declarations of rights and Magna Carta. James
Madison proposed amendments in 1789; Congress submitted 12 articles to the states. Ten were ratified in 1791, one became the Twenty-seventh Amendment in 1992,
and one remains pending
</item 17>

<item 18>
The 1919 Rowlatt Act’s sweeping powers sparked nonviolent campaigns for civil liberties and limits on government. Ireland inspired Indian constitutional
thinking, including social and economic directives. The 1928 Nehru Commission proposed fundamental rights, minority representation, universal suffrage, and
limits on government. In 1931, Congress endorsed civil and socioeconomic rights; its later socialist influence drew on Soviet ideas about citizens’ duties. The
Constituent Assembly began work in 1946, with Rajendra Prasad as
</item 18>

<item 19>
This passage is a list of references concerning the U.S. Bill of Rights and debates over its adoption. It cites works by Labunski, Rakove, Beeman, Hamilton and
colleagues, and Brutus, along with Jefferson’s 1789 letter to Madison and an essay on opposition to a Bill of Rights in *The Founders’ Constitution*. Several
sources were retrieved in 2006 and 2014.
</item 19>

<item 20>
Cyrus Cylinder
121 ( author unknown ) ; Jump up ^ Damien Kingsbury , Human Rights in Asia : A Reassessment of the Asian Values Debate ( Macmillan , 2008 ) page 21 ; Sabine C.
Carey , The Politics of Human Rights : The Quest for Dignity ( 2010 ) p 19 ; Paul Gordon Lauren , The Evolution of International Human Rights ( 2003 ) Page 11 ;
Willem Adriaan Veenhoven , Case Studies on Human Rights and Fundamental Freedoms : A World Survey : Volume 1 ( 1975 ) Page 244 Jump up ^ Decolonisation ,
Globalisation : Language - in - Education Policy and Practice , Peter W. Martin , p. 99 Jump up ^ Talbott , W.J. Which Rights Should be Universal ? , p. 40 .
Oxford University Press US , 2005 . ISBN 978 - 0 - 19 - 517347 - 5 Jump up ^ Abtahi , pp. 1 -- 38 . Jump up ^ Cited in Shabani , p.
</item 20>
=== END ITEM id=f445a2152853bcc4 ===

=== ITEM id=c66539af46255162 ===
Gold sentences and facts:
Sentence 0: Duncan 's diagnosis was publicly confirmed during a CDC news conference the same day . That evening , Duncan reported feeling better and requested to watch a movie . The following morning , Duncan was breathing rapidly and complaining of `` pain all over '' . By the afternoon , however , he was able to eat , and the doctor noted that he was feeling better . The next day , October 3 , Duncan again reported feeling abdominal pain . That evening , the hospital contacted Chimerix , a biotechnology company developing Brincidofovir to combat the disease . The next day , Duncan 's organs were failing , and he was intubated to help him breathe . In the afternoon , the hospital began administering Brincidofovir . Nurses Nina Pham and Amber Joy Vinson continued to care for Duncan around the clock . On October 7 , the hospital reported that Duncan 's condition was improving . However , Duncan died at 7 : 51 a.m. on October 8 , becoming the first person to die in the United States of Ebola virus disease and the index patient for the later infections of nurses Pham and Vinson .
  Fact 0.0: The CDC confirmed Duncan's Ebola diagnosis at a news conference on the same day.
  Fact 0.1: That evening, Duncan reported feeling better and requested to watch a movie.
  Fact 0.2: The following morning, Duncan was breathing rapidly and complaining of 'pain all over'.
  Fact 0.3: By the afternoon, Duncan was able to eat.
  Fact 0.4: By the afternoon, the doctor noted that Duncan was feeling better.
  Fact 0.5: On October 3, Duncan again reported feeling abdominal pain.
  Fact 0.6: That evening, October 3, the hospital contacted Chimerix.
  Fact 0.7: Chimerix is a biotechnology company developing Brincidofovir to combat the disease.
  Fact 0.8: On October 4, Duncan's organs were failing.
  Fact 0.9: On October 4, Duncan was intubated to help him breathe.
  Fact 0.10: On October 4 in the afternoon, the hospital began administering Brincidofovir to Duncan.
  Fact 0.11: Nurses Nina Pham and Amber Joy Vinson continued to care for Duncan around the clock.
  Fact 0.12: On October 7, the hospital reported that Duncan's condition was improving.
  Fact 0.13: Duncan died at 7:51 a.m. on October 8.
  Fact 0.14: Duncan became the first person to die in the United States of Ebola virus disease.
  Fact 0.15: Duncan was the index patient for the later infections of nurses Pham and Vinson.
Sentence 1: In December 2014 , Ebola virus cases in the United States occurred due to four laboratory - confirmed cases of Ebola virus disease ( commonly known as `` Ebola '' ) in the United States . Eleven cases have been reported , including these four cases and seven cases medically evacuated from other countries ; the first was reported in September 2014 . Nine of the people contracted the disease outside the US and traveled into the country , either as regular airline passengers or as medical evacuees ; of those nine , two died . Two people have contracted Ebola in the United States . Both were nurses who treated an Ebola patient ; both have recovered .
  Fact 1.0: In December 2014, Ebola virus cases occurred in the United States due to four laboratory-confirmed cases of Ebola virus disease in the United States.
  Fact 1.1: Ebola virus disease is commonly known as Ebola.
  Fact 1.2: Eleven Ebola cases have been reported.
  Fact 1.3: The eleven reported cases include the four cases diagnosed in the United States and seven cases medically evacuated from other countries.
  Fact 1.4: The first of the eleven cases was reported in September 2014.
  Fact 1.5: Nine of the eleven cases contracted the disease outside the US and traveled into the country.
  Fact 1.6: The nine people traveled into the country either as regular airline passengers or as medical evacuees.
  Fact 1.7: Two of those nine people died.
  Fact 1.8: Two people have contracted Ebola in the United States.
  Fact 1.9: Both people who contracted Ebola in the United States were nurses who treated an Ebola patient.
  Fact 1.10: Both nurses have recovered.
Sentence 2: On September 30 , 2014 , the CDC announced that Thomas Eric Duncan , a reportedly 42 - year - old ( later corrected by CDC reports as a 45 - year - old ) Liberian national visiting the United States from Liberia , had been diagnosed with Ebola in Dallas , Texas . Duncan , who had been visiting family in Dallas , was treated at Texas Health Presbyterian Hospital Dallas . By October 4 , Duncan 's condition had deteriorated from `` serious but stable '' to `` critical '' . On October 8 , Duncan died of Ebola. The other three cases diagnosed in the United States as of October 2014 were :
  Fact 2.0: The CDC announced on September 30, 2014 that Thomas Eric Duncan had been diagnosed with Ebola in Dallas, Texas.
  Fact 2.1: Thomas Eric Duncan was reportedly 42 years old.
  Fact 2.2: CDC reports later corrected Thomas Eric Duncan's age to 45 years old.
  Fact 2.3: Thomas Eric Duncan was a Liberian national.
  Fact 2.4: Thomas Eric Duncan was visiting the United States from Liberia.
  Fact 2.5: Thomas Eric Duncan had been visiting family in Dallas.
  Fact 2.6: Thomas Eric Duncan was treated at Texas Health Presbyterian Hospital Dallas.
  Fact 2.7: By October 4, Thomas Eric Duncan's condition had deteriorated from 'serious but stable' to 'critical'.
  Fact 2.8: Thomas Eric Duncan died of Ebola on October 8.
  Fact 2.9: Three other cases were diagnosed in the United States as of October 2014, and they are listed after this sentence.
Sentence 3: Ebola virus disease in the U.S. Map of Ebola cases and infrastructure throughout the U.S. Cases contracted in the U.S. Cases first diagnosed in U.S. Cases evacuated to U.S. from other countries 7 Total cases 11 Deaths Recoveries from Ebola 9 Active cases 0
  Fact 3.0: The page is about Ebola virus disease in the U.S.
  Fact 3.1: The page includes a map of Ebola cases and infrastructure throughout the U.S.
  Fact 3.2: The page has categories for cases contracted in the U.S., cases first diagnosed in the U.S., and cases evacuated to the U.S. from other countries.
  Fact 3.3: The table lists 7 cases evacuated to the U.S. from other countries.
  Fact 3.4: The table lists 11 total cases.
  Fact 3.5: The table has a 'Deaths' label.
  Fact 3.6: The table lists 9 recoveries from Ebola.
  Fact 3.7: The table lists 0 active cases.

Retrieved items:
<item 1>
During the 2014 West African Ebola epidemic, seven Americans infected while assisting the response were medically evacuated to the U.S. for treatment. Kent
Brantly, Nancy Writebol, Rick Sacra, journalist Ashoka Mukpo and New York physician Craig Spencer recovered; Spencer’s case prompted airport screening, traveler
monitoring and state quarantine rules. Martin Salia arrived critically ill at Nebraska Medical Center and died despite intensive care, survivor plasma and
experimental ZMapp. With no FDA-approved drug or vaccine, care
</item 1>

<item 2>
In 2014, nine people who contracted Ebola abroad entered the United States; two died. Four cases were diagnosed in the country: Liberian visitor Thomas Eric
Duncan, who became ill in Dallas and died October 8, and nurses Nina Pham and Amber Vinson, who caught Ebola while treating him and recovered, plus physician
Craig Spencer, infected while working in Guinea, who recovered. The nurses were the only locally transmitted cases; no one contracted Ebola in the U.S. and
died. Hundreds
</item 2>

<item 3>
Starting in September 2014, the United States reported 11 Ebola cases: four diagnosed domestically and seven patients medically evacuated from other countries.
Nine patients recovered, two died, and no cases remained active.
</item 3>

<item 4>
Ebola virus cases in the United States
October 14 , 2014 , Amber Joy Vinson , another nurse who treated Duncan . October 23 , 2014 , physician Craig Spencer , diagnosed in New York City ; he had just
returned from working with Doctors Without Borders in Guinea , a country in west Africa . Hundreds of people were tested or monitored for potential Ebola virus
infection , but the two nurses were the only confirmed cases of locally transmitted Ebola . Public health experts and the Obama administration opposed
instituting a travel ban on Ebola endemic areas , stating that it would be ineffective and would paradoxically worsen the situation . No one both contracted and
died of Ebola virus disease while in the United States . No new cases have been diagnosed in the United States since Craig Spencer was released from a New York
City hospital on November 11 , 2014 . Contents ( hide ) 1 Cases diagnosed in U.S. 1.1 First case : Thomas Eric Duncan 1.1. 1 Thomas Eric Duncan in Liberia 1.1.
2 Duncan 's illness in Dallas 1.1. 3 Contact tracing 1.1.
</item 4>

<item 5>
Ebola virus cases in the United States
( edit ) Articles related to the West African Ebola virus epidemic Overview Ebola virus disease Timeline of the epidemic Responses to the epidemic Timeline ,
tables and graphs Ebola virus disease treatment research Post-Ebola virus syndrome Ebola vaccine Nations with widespread cases Guinea Liberia Sierra Leone Other
affected nations Mali Nigeria Senegal Spain United States United Kingdom Italy Other outbreaks List of Ebola outbreaks 1976 Zaire outbreak 2014 DR Congo
outbreak List of epidemics First case : Thomas Eric Duncan ( edit ) Main article : Thomas Eric Duncan Thomas Eric Duncan in Liberia ( edit ) Thomas Eric Duncan
was from Monrovia , Liberia , to date the country hit hardest by the Ebola virus epidemic . Duncan worked as a personal driver for the general manager of
Safeway Cargo , a FedEx contractor in Liberia . According to manager Henry Brunson , Duncan had abruptly quit his job on September 4 , 2014 , giving no reason .
On September 15 , 2014 , the family of Marthalene Williams , who later died of Ebola virus disease , could not call an ambulance to transfer the pregnant
Williams to a hospital . Duncan , their tenant , helped to transfer Williams by taxi to an Ebola treatment ward in Monrovia .
</item 5>

<item 6>
Ebola virus cases in the United States
WYFF4 . Retrieved October 3 , 2014 . Jump up ^ `` First US Ebola case Thomas Duncan ' critical ' '' . BBC News . October 4 , 2014 . Retrieved October 4 , 2014 .
Jump up ^ `` Texas Ebola patient dies '' . CNN . October 8 , 2014 . Retrieved October 8 , 2014 . ^ Jump up to : Fernandez , Manny ( October 12 , 2014 ) . ``
Texas Health Worker Tests Positive for Ebola '' . New York Times . Retrieved October 12 , 2014 . Jump up ^ `` Ebola outbreak : Second Texas health worker '
tests positive ' '' . BBC News . October 15 , 2014 . Retrieved October 15 , 2014 . ^ Jump up to : `` New York Doctor Just Back From Africa Has Ebola '' . NBC
News . October 23 , 2014 . Retrieved October 23 , 2014 . Jump up ^ Dan Diamond ( October 20 , 2014 ) .
</item 6>

<item 7>
Ebola virus cases in the United States
Jump up ^ `` First diagnosed case of Ebola in the U.S. '' CNN . September 30 , 2014 . Retrieved October 27 , 2014 . Jump up ^ `` New Details About Ebola In
Dallas Revealed In CDC Report '' . HuffingtonPost . November 14 , 2014 . Retrieved November 14 , 2014 . Jump up ^ CDC confirms first ever Ebola case in United
States , cdc.gov ; accessed October 9 , 2014 . Jump up ^ Fernandez , Manny ; Philipps , Dave ( October 9 , 2014 ) . `` Death of Thomas Eric Duncan in Dallas
Fuels Alarm Over Ebola '' . The New York Times . Retrieved October 9 , 2014 . ^ Jump up to : Fernandez , Manny ; Onishi , Norimitsu ( October 1 , 2014 ) . ``
U.S. Patient Aided Ebola Victim in Liberia '' . The New York Times . ^ Jump up to : `` Thomas Eric Duncan : From healthy to Ebola '' . WYFF4 . Retrieved October
3 , 2014 .
</item 7>

<item 8>
Ebola virus cases in the United States
Medical evacuations from West Africa ( edit ) Local transmissions -- no deaths : Texas Initial cases -- deaths : Texas Initial cases -- no deaths : New York
Medically evacuated cases -- no deaths : Georgia , Maryland Medically evacuated cases -- deaths : Nebraska By the time the Ebola virus epidemic in West Africa
was over in June 2016 , seven Americans had been evacuated to the U.S. for treatment after contracting Ebola virus while working with medical teams trying to
stop the epidemic . Kent Brantly , a physician and medical director in Liberia for the aid group Samaritan 's Purse , and co-worker Nancy Writebol were infected
in July 2014 , while working in Monrovia . Both were flown to the United States at the beginning of August via the CDC 's Aeromedical Biological Containment
System for further treatment in Atlanta 's Emory University Hospital . On August 21 , Brantly and Writebol recovered and were discharged . Brantly has since
donated blood to three others with Ebola ( Sacra , Mukpo and Pham ) .
</item 8>

<item 9>
Ebola virus cases in the United States
Retrieved October 7 , 2014 . Jump up ^ Sifferlin , Alexandra ( October 7 , 2014 ) . `` Dallas Ebola Patient Improves Slightly '' . TIME.com . Retrieved October
8 , 2014 . Jump up ^ `` Texas Ebola Patient Thomas Eric Duncan Has Died '' . ABC News . Retrieved October 8 , 2014 . Jump up ^ `` Cases of Ebola Diagnosed in
the United States '' . CDCP . Retrieved October 16 , 2014 . Jump up ^ `` Found : Homeless Man Sought in Ebola Case Being Monitored '' . NBC News . October 5 ,
2014 . Retrieved October 5 , 2014 . Jump up ^ `` 10 people at ' high risk ' for Ebola as 50 people monitored daily after contact with Dallas Ebola patient '' .
New York Daily News . October 3 , 2014 . Retrieved October 3 , 2014 . Jump up ^ `` Hospital : Dallas Ebola patient in critical condition '' . CNN . October 4 ,
2014 .
</item 9>

<item 10>
Ebola virus cases in the United States
In addition , on September 21 , a CDC employee , who showed no symptoms of the disease , was flown back to the United States as a preventative measure after low
- risk exposure with a healthcare worker ; he posed no risks to his family or the United States , and he is not known to have died . On September 28 , a fourth
American doctor was admitted to National Institutes of Health hospital . On October 2 , NBC News photojournalist Ashoka Mukpo , covering the outbreak in Liberia
, tested positive for Ebola after showing symptoms . Four other members of the NBC team , including physician Nancy Snyderman , were being closely monitored for
symptoms . Mukpo was evacuated on October 6 to the University of Nebraska Medical Center for treatment in their isolation unit . On October 21 , Mukpo was
declared Ebola - free and allowed to return to his home in Rhode Island . A government official in Sierra Leone announced on November 13 , that a doctor from
Sierra Leone , a permanent resident of the United States married to a U.S. citizen , would be transported to the Nebraska Medical Center for treatment for Ebola
. The doctor , identified later as Dr.
</item 10>

<item 11>
During the 2014 Ebola outbreak, 11 cases were reported in the U.S., including seven patients medically evacuated from West Africa; two patients died. Thomas
Eric Duncan, the first U.S.-diagnosed case, died in Dallas after initially being discharged, and nurses Nina Pham and Amber Vinson recovered after becoming
infected while treating him. Craig Spencer also recovered. Vinson’s travel prompted quarantines and scrutiny of screening. The response drew criticism over CDC
guidance, protective equipment, training
</item 11>

<item 12>
In 2014, Thomas Eric Duncan contracted Ebola in Liberia, became the first case diagnosed in the U.S., and died in Dallas on October 8 after an initial hospital
visit and release. Nurses Nina Pham and Amber Vinson, infected while treating him, and New York doctor Craig Spencer recovered; these were the only locally
transmitted cases. Overall, 11 cases were reported, including seven medical evacuations; two patients died. Coverage also addressed contact monitoring,
treatment, racial-bias allegations,
</item 12>

<item 13>
Ebola virus cases in the United States
CBS News . November 13 , 2014 . Jump up ^ Sieff , Kevin ( November 17 , 2014 ) . `` A doctor 's mistaken Ebola test : ' We were celebrating ... Then everything
fell apart ' '' . Washington Post . Jump up ^ `` Martin Salia , Surgeon With Ebola , Arrives in Nebraska From Sierra Leone '' . New York Times . November 15 ,
2014 . Retrieved November 16 , 2014 . Jump up ^ Goodnough , Abby ; Trenchard , Tommy ( November 17 , 2014 ) . `` Doctor Being Treated for Ebola in Omaha Dies ''
. The New York Times . Jump up ^ U.S.
</item 13>

<item 14>
Ebola virus cases in the United States
Nine of the people contracted the disease outside the US and traveled into the country , either as regular airline passengers or as medical evacuees ; of those
nine , two died . Two people have contracted Ebola in the United States . Both were nurses who treated an Ebola patient ; both have recovered . On September 30
, 2014 , the CDC announced that Thomas Eric Duncan , a reportedly 42 - year - old ( later corrected by CDC reports as a 45 - year - old ) Liberian national
visiting the United States from Liberia , had been diagnosed with Ebola in Dallas , Texas . Duncan , who had been visiting family in Dallas , was treated at
Texas Health Presbyterian Hospital Dallas . By October 4 , Duncan 's condition had deteriorated from `` serious but stable '' to `` critical '' . On October 8 ,
Duncan died of Ebola. The other three cases diagnosed in the United States as of October 2014 were : October 11 , 2014 , a nurse , Nina Pham , who had provided
care to Duncan at the hospital . October 14 , 2014 , Amber Joy Vinson , another nurse who treated Duncan .
</item 14>

<item 15>
Ebola virus cases in the United States
The next day , October 3 , Duncan again reported feeling abdominal pain . That evening , the hospital contacted Chimerix , a biotechnology company developing
Brincidofovir to combat the disease . The next day , Duncan 's organs were failing , and he was intubated to help him breathe . In the afternoon , the hospital
began administering Brincidofovir . Nurses Nina Pham and Amber Joy Vinson continued to care for Duncan around the clock . On October 7 , the hospital reported
that Duncan 's condition was improving . However , Duncan died at 7 : 51 a.m. on October 8 , becoming the first person to die in the United States of Ebola
virus disease and the index patient for the later infections of nurses Pham and Vinson . Contact tracing ( edit ) On October 5 , the CDC announced it had lost
track of a homeless man who had been in the same ambulance as Duncan . They announced efforts were underway to find the man and place him in a comfortable and
compassionate monitoring environment . Later that day , the CDC announced that the man had been found and was being monitored .
</item 15>

<item 16>
Ebola virus cases in the United States
See also ( edit ) Ebola virus epidemic in Guinea Ebola virus epidemic in Liberia Ebola virus epidemic in Nigeria Ebola virus epidemic in Sierra Leone Ebola
virus disease in Spain List of Ebola outbreaks West Nile virus in the United States Notes ( edit ) Jump up ^ Duncan contracted Ebola in Liberia and was
diagnosed in the U.S. Two of the victims had had direct contact with Duncan . One victim was diagnosed in New York City ; his case is unrelated to the Texas
cases . ^ Jump up to : This takes into account the seven Americans who were medically evacuated from West Africa with Ebola . References ( edit ) Jump up ^ ``
Who are the American Ebola patients ? '' , CNN , October 6 , 2014 Jump up ^ `` Nebraska Hospital : Surgeon With Ebola Has Died '' . ABC News . November 17 ,
2014 . Retrieved November 17 , 2014 . Jump up ^ `` 2014 Ebola Outbreak - Case Count '' . CDC . December 15 , 2014 . Retrieved December 16 , 2014 . Jump up ^ ``
First diagnosed case of Ebola in the U.S. '' CNN .
</item 16>

<item 17>
Ebola virus cases in the United States
In both cases , affected staff were sent home until cleared by health officials . School officials said that they had been assured by city health officials that
there was no risk and that the disinfection was `` strictly precautionary '' . Three schools in the Belton Independent School District in Belton , Texas , were
also closed . Infectious disease experts considered these closures to be an overreaction and were concerned that it would frighten the public into believing
that Ebola is a greater danger than it actually is . In Hazlehurst , Mississippi , in response to numerous parents keeping their children from attending school
, a principal at Hazlehurst Middle School , agreed to take personal vacation time after he had traveled to Zambia , a country with no current Ebola cases and
3,000 miles away from West Africa . Treatment ( edit ) Biocontainment units in the U.S. ( edit ) Corridor of NIH Special Clinical Studies Unit , a specialized
biocontainment unit . The negative - pressure anterooms on the left lead to negative - pressure patient rooms ( not shown in the picture ) . The United States
has the capacity to isolate and manage 11 patients in four specialized biocontainment units .
</item 17>

<item 18>
The text concerns U.S. Ebola cases during the 2014 outbreak. Thomas Duncan contracted Ebola in Liberia and was diagnosed in the United States; two patients had
direct contact with him, while a New York City case was unrelated to the Texas cases. Seven Americans medically evacuated from West Africa were included in the
overall count. Journalist Ashoka Mukpo recovered, but surgeon Martin Salia, treated in Nebraska after infection in Sierra Leone, died on November 17, 2014.
</item 18>

<item 19>
The references document the 2014 U.S. Ebola cases: Thomas Eric Duncan, infected while helping a victim in Liberia, became the first diagnosed case in the United
States and died in Dallas on October 8. Two Texas health workers later tested positive, followed by a New York doctor recently returned from Africa. Coverage
also addressed exposure monitoring, public concern and stigma, travel-ban debate, and Dallas being declared Ebola-free in November.
</item 19>

<item 20>
Ebola virus cases in the United States
Ebola virus cases in the United States - wikipedia Ebola virus cases in the United States Jump to : navigation , search This article is about Ebola virus cases
in the United States starting in 2014 . For the 2013 - 2016 outbreak in Africa , see Ebola virus epidemic in West Africa . For the U.S. discovery of a different
species of the Ebolavirus genus in 1989 , see Reston virus . Ebola virus disease in the U.S. Map of Ebola cases and infrastructure throughout the U.S. Cases
contracted in the U.S. Cases first diagnosed in U.S. Cases evacuated to U.S. from other countries 7 Total cases 11 Deaths Recoveries from Ebola 9 Active cases 0
In December 2014 , Ebola virus cases in the United States occurred due to four laboratory - confirmed cases of Ebola virus disease ( commonly known as `` Ebola
'' ) in the United States . Eleven cases have been reported , including these four cases and seven cases medically evacuated from other countries ; the first
was reported in September 2014 .
</item 20>
=== END ITEM id=c66539af46255162 ===
