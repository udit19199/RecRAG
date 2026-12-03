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

=== ITEM id=37a4060b1669dac7 ===
Gold sentences and facts:
Sentence 0: Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983. The show starred Betty White, who won an Emmy award for her work on the show, with Steve Day announcing.
  Fact 0.0: Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983.
  Fact 0.1: Betty White starred in Just Men!
  Fact 0.2: Betty White won an Emmy award for her work on Just Men!
  Fact 0.3: Steve Day announced Just Men!
Sentence 1: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 1.0: The television industry developed in New York and is a significant employer in the city's economy.
  Fact 1.1: The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC.
  Fact 1.2: Many cable networks are based in New York City, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 1.3: The City of New York operates a public broadcast service, NYCTV.
  Fact 1.4: NYCTV has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
Sentence 2: Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers. The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere on February 7, 2018 and conclude on February 25, 2018.
  Fact 2.0: Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin-off series of the American reality television series Big Brother.
  Fact 2.1: The Celebrity Big Brother season will air during the winter of the 2017–18 network television season on CBS.
  Fact 2.2: The Celebrity Big Brother season will be the second U.S. Big Brother season to air outside the usual summer television season.
  Fact 2.3: The first U.S. Big Brother season to air outside the usual summer television season was Big Brother 9 in 2008.
  Fact 2.4: Julie Chen will return as host of Celebrity Big Brother.
  Fact 2.5: Allison Grodner and Rich Meehan will return as executive producers of Celebrity Big Brother.
  Fact 2.6: Celebrity Big Brother will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America.
  Fact 2.7: CBS announced that Celebrity Big Brother is set to premiere on February 7, 2018.
  Fact 2.8: CBS announced that Celebrity Big Brother is set to conclude on February 25, 2018.

Retrieved items:
<item 1>
The Big Story (radio and TV series)
The Big Story is an American radio and television crime drama which dramatized the true stories of real-life newspaper reporters. The only continuing character
was the narrator, Bob Sloane.
</item 1>

<item 2>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 35 January 20, 2017 (2017
- 01 - 20) November 17, 2017 (2017 - 11 - 17) 16 TBA January 19, 2018 (2018 - 01 - 19) TBA
</item 2>

<item 3>
The Big Broadcast of 1936
The Big Broadcast of 1936 is a 1935 American comedy film directed by Norman Taurog, and is the second in the series of Big Broadcast movies.
</item 3>

<item 4>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 4>

<item 5>
The Comedy Company
The Comedy Company was an Australian comedy television series first aired from 16 February 1988 until about 11 November 1990 on Network Ten, Sunday night and
was created and directed by cast member Ian McFadyen, and co directed and produced by Jo Lane. The show largely consisted of sketch comedy in short segments,
much in the tradition of earlier Sketch comedy shows, "The Mavis Bramston Show", "The Naked Vicar Show", "Australia You're Standing In It", and "The
D-Generation". The majority of the filming took place in Melbourne. The show and characters had a significant effect on Australian pop culture, and had a cult
following particularly on Australian youth. The word "bogan" was popularised by "The Comedy Company" character Kylie Mole, portrayed by Mary-Anne Fahey.
</item 5>

<item 6>
Men Behaving Badly
Men Behaving Badly is a British sitcom that was created and written by Simon Nye. It follows the lives of Gary Strang (Martin Clunes) and his flatmates Dermot
Povey (Harry Enfield; series 1 only) and Tony Smart (Neil Morrissey; series 2 onwards). It was first broadcast on ITV in 1992. A total of six series were made,
along with a Christmas special and a trilogy of episodes that make up the feature length "last orders".
</item 6>

<item 7>
Bob Cesca
Bob Cesca (born July 12, 1971) is an American director, producer, writer, actor, blogger and political commentator. He is the Managing Editor of "The Daily
Banter", a news and opinion site founded by Ben Cohen, where he also writes a daily political column. He's also a regular contributor for "Salon.com".
</item 7>

<item 8>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 8>

<item 9>
On Broadway (film)
On Broadway is an independent film, shot in Boston in May 2006, starring Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler
and Will Arnett.
</item 9>

<item 10>
La Ferme Célébrités
La Ferme Célébrités is the French version of the international TV show "The Farm", produced in France by Endemol and broadcast on TF1. A certain number of
B-List celebrities (about 14) appear on it. The show was running in 2004 and 2005, then in 2010. It was hosted by Christophe Dechavanne and Patrice Carmouze in
2004 and 2005 . The farm was located in Visan, Vaucluse in the first seasons. For the season 3, the farm is located in South Africa, Benjamin Castaldi (who
hosted the French Pop Idol and the French Big Brother, "Secret Story") and Jean-Pierre Foucault (Miss France and Who wants to be a millionaire?) are the new
hosts.
</item 10>

<item 11>
Sky UK
The service started on 1 September 1993 based on the idea from the then chief executive officer, Sam Chisholm and Rupert Murdoch, of converting the company
business strategy to an entirely fee-based concept. The new package included four channels formerly available free-to-air, broadcasting on Astra's satellites,
as well as introducing new channels. The service continued until the closure of BSkyB's analogue service on 27 September 2001, due to the launch and expansion
of the Sky Digital platform. Some of the channels did broadcast either in the clear or soft encrypted (whereby a Videocrypt decoder was required to decode,
without a subscription card) prior to their addition to the Sky Multichannels package. Within two months of the launch, BSkyB gained 400,000 new subscribers,
with the majority taking at least one premium channel as well, which helped BSkyB reach 3.5 million households by mid-1994. Michael Grade criticized the
operations in front of the Select Committee on National Heritage, mainly for the lack of original programming on many of the new channels.
</item 11>

<item 12>
General Hospital
General Hospital (commonly abbreviated GH) is an American daytime television medical drama. It is listed in Guinness World Records as the longest - running
American soap opera in production and the second longest - running drama in television in American history after Guiding Light. Concurrently, it is the world's
third longest - running scripted drama series in production after British serials The Archers and Coronation Street, as well as the world's second - longest -
running televised soap opera still in production. General Hospital premiered on the ABC television network on April 1, 1963. Same - day broadcasts as well as
classic episodes were aired on SOAPnet from January 20, 2000, to December 31, 2013, following Disney - ABC's decision to discontinue the network. General
Hospital is the longest - running serial produced in Hollywood, and the longest - running entertainment program in ABC television history. It holds the record
for most Daytime Emmy Awards for Outstanding Drama Series, with 13 wins.
</item 12>

<item 13>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme is expected to begin on 20 March 2018. The series was confirmed in August 2017. The cast
members for this series were confirmed on 20 February 2018, and includes Geordie Shore star Marnie Simpson as well as The X Factor contestant, and Stereo Kicks
and Union J singer Casey Johnson.
</item 13>

<item 14>
Who Wants to Be a Millionaire?
Who Wants to Be a Millionaire? (informally Millionaire) is an international television game show franchise of British origin, created by David Briggs, Mike
Whitehill and Steven Knight. In its format, currently owned and licensed by Sony Pictures Television, large cash prizes are offered for correctly answering a
series of multiple - choice questions of increasing (or, in some cases, random) difficulty. The maximum cash prize (in the original British version) was one
million pounds. Most international versions offer a top prize of one million units of the local currency.
</item 14>

<item 15>
The Young and the Restless
The Young and the Restless (often abbreviated as Y&R) is an American television soap opera created by William J. Bell and Lee Phillip Bell for CBS. The show is
set in a fictionalized version of Genoa City, Wisconsin. First broadcast on March 26, 1973, "The Young and the Restless" was originally broadcast as half-hour
episodes, five times a week. The show expanded to one-hour episodes on February 4, 1980. In 2006, the series began airing encore episodes weeknights on SOAPnet
until 2013, when it moved to TVGN (now Pop). As of July 1, 2013, Pop still airs the encore episodes on weeknights. The series is also syndicated
internationally.
</item 15>

<item 16>
Brittany Petros
Brittany Petros (born September 9, 1974) is an American actress, producer, and television personality. She first rose to fame as a cast member on the first
season of the reality-television competition "Big Brother" (2000), and has since gone on to appear as an actress in various roles. She has also done extensive
work in production and casting roles.
</item 16>

<item 17>
The Million Dollar Drop
The Million Dollar Drop is a game show which airs on Nine Network in Australia and is based on the UK series "The Million Pound Drop Live". However, unlike the
original UK version, it is not broadcast live, and there are several changes to the format. The show premiered on 21 March 2011 and is hosted by Eddie McGuire.
</item 17>

<item 18>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 18>

<item 19>
Ex on the Beach (British series 7)
The seventh series of Ex on the Beach, a British television programme is expected to begin on 20 June 2017 on MTV. The series was confirmed on 26 February 2017.
The group of cast for this series include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island contestants Max Morley and Josh Ritchie, as well as
Beauty School Cop Outs cast member Savannah Kemplay. Star of series five David Hawley also featured in this series. Marty and Josh had also previously appeared
in the third and sixth series of the show respectively.
</item 19>

<item 20>
Hallmark Movies & Mysteries
Hallmark Movies & Mysteries Launched January 20, 2004; 14 years ago (2004 - 01 - 20) Owned by Crown Media Holdings Picture format 1080i (HDTV) (HD feed
downgraded to letterboxed 480i for SDTVs) Country United States Language English Broadcast area Nationwide Headquarters Studio City, Los Angeles, California
Formerly called Hallmark Movie Channel (2004 -- 2014) Sister channel (s) Hallmark Channel Hallmark Drama Website Official website Availability Satellite DirecTV
565 (HD) Dish Network 187 (HD / SD) 9444 (HD) Cable Available on many cable systems check local listings IPTV Verizon FiOS 739 (HD) 239 (SD) AT&T U-verse 1366
(HD) 366 (SD) Sling TV Internet Protocol television PlayStation Vue Internet Protocol television
</item 20>

<item 21>
999 ABC Broken Hill
999 ABC Broken Hill is an ABC Local Radio station based in Broken Hill and broadcasting to the surrounding outback region in New South Wales, including the
towns of Menindee, White Cliffs and Silverton.
</item 21>

<item 22>
MacGruder and Loud
This was one of the few failures from Aaron Spelling's production company in its history, since it was picked by ABC to debut right after the Super Bowl in 1985
and was heavily promoted during the game. The promotion resulted in high ratings at first, but the series was cancelled three months into its run, after ranking
40th out of 104 programs that aired that season with an average 15.76 household rating, according to TVTango.com. The ratings decline was blamed on ABC's
repeated changing of the show's timeslot before settling on Monday nights at 10:00 p.m., known as "the graveyard slot."
</item 22>

<item 23>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme was confirmed in August 2017 after it was reported that Geordie Shore cast member Marnie
Simpson had joined the show. With this it was announced that filming for the series had already begun.
</item 23>

<item 24>
BBC Television
On 1 September 1939, two days before Britain declared war on Germany, the station was taken off air with little warning; the government was concerned that the
VHF transmissions would act as a beacon to enemy aircraft homing in on London. Also, many of the television service's technical staff and engineers would be
needed for the war effort, in particular on the radar programme. The last programme transmitted was a Mickey Mouse cartoon, Mickey's Gala Premier (1933), which
was followed by test transmissions; this account refuted the popular memory according to which broadcasting was suspended before the end of the cartoon.
</item 24>

<item 25>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 25>

<item 26>
Who Wants to Be a Superhero?
Who Wants to Be a Superhero? was a super hero genre reality TV series broadcast on the Sci Fi Channel produced by Nash Entertainment and POW! Entertainment. The
show was created by Stan Lee and Nash Entertainment. a junior version of the show was broadcast on BBC Two/CBBC in the UK.
</item 26>

<item 27>
Ex on the Beach (British series 9)
The ninth series of Ex on the Beach, a British television programme began on 15 August 2018, The series was confirmed at the end of the eighth series final
episode in May 2018. The cast members for this series were confirmed on 23 July 2018, and features former Made in Chelsea cast member Daisy Robins, as well as
The Valleys star Natalee Harris. The series was filmed in Tulum, Mexico at the luxury villa Playaakun. This series it was revealed that the exes would have more
power than ever before, as the ``Tablet of Terror ''continued to throw twists at them.
</item 27>

<item 28>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 28>

<item 29>
Chris Bury
Christopher Robert "Chris" Bury (born December 10, 1953) is an American journalist at Al Jazeera America, where he is a correspondent for America Tonight. He is
best known for being a correspondent at ABC News "Nightline", where he also served as substitute anchor. Bury was also a national correspondent based in Chicago
for "World News with Diane Sawyer" and "Good Morning America".
</item 29>

<item 30>
List of Black-ish episodes
Black - ish is an American television sitcom broadcast on ABC created by Kenya Barris. The single - camera comedy centers on an upper - middle - class African -
American family and premiered on September 24, 2014. On March 3, 2016, the show was renewed by ABC for a third season, which premiered on September 21, 2016. On
May 10, 2017, ABC renewed the series for a fourth season, which premiered on October 3, 2017. On May 11, 2018, ABC renewed the show for a fifth season, which
will premiere on October 16, 2018.
</item 30>

<item 31>
CBC Television
Some stations that broadcast from smaller cities are private affiliates of the CBC, that is, stations which are owned by commercial broadcasters but
predominantly incorporate CBC programming within their schedules. Such stations generally follow the CBC schedule, airing a minimum 40 hours per week of network
programming. However, they may opt out of some CBC programming in order to air locally produced programs, syndicated series or programs purchased from other
broadcasters, such as CTV Two, which do not have a broadcast outlet in the same market. In these cases, the CBC programming being displaced may be broadcast at
a different time than the network, or may not be broadcast on the station at all. Most private affiliates generally opt out of CBC's afternoon schedule and
Thursday night arts programming. Private affiliates carry the 10 p.m. broadcast of The National as a core part of the CBC schedule, but generally omitted the 11
p.m. repeat (which is no longer broadcast). Most private affiliates produce their own local newscasts for a duration of at least 35 minutes. Some of the private
affiliates have begun adding CBC's overnight programming to their schedules since the network began broadcasting 24 hours a day.
</item 31>

<item 32>
Borat's Television Programme
Borat's Television Programme is a two-part compilation spin-off of "Da Ali G Show" by British television station Channel 4. The show features Borat Sagdiyev (,
) in the United States learning about the local culture and customs, much in the vein of the later movie "Borat: Cultural Learnings of America for Make Benefit
Glorious Nation of Kazakhstan". The two episodes contain Borat and Brüno segments from "Ali G in da USA", along with new and unseen interviews and shenanigans.
</item 32>

<item 33>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 33>

<item 34>
American Chronicles
American Chronicles is a documentary television program that was broadcast by Fox Broadcasting Company as part of its 1990 fall lineup.
</item 34>

<item 35>
Politically Incorrect
Politically Incorrect was an American late-night, half-hour political talk show hosted by Bill Maher that aired from 1993 to 2002. It premiered on Comedy
Central in 1993, moved to ABC in January 1997, and was canceled in 2002.
</item 35>

<item 36>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 36>

<item 37>
Family Guy
In the United Kingdom, Family Guy premiered in September 1999, originally on Channel 4 and Sky One. In January 2005, FX (now Fox) began broadcasting the show.
From October 2005, BBC Two started screening Family Guy before switching to BBC Three on September 2006. In March 2015, it was announced that season 14 of
Family Guy and all of MacFarlane's other cartoons will transfer to ITV2, premiering on February 29, 2016, while the BBC would continue to hold the rights until
2017 for older episodes.
</item 37>

<item 38>
PGA Tour on ABC
PGA Tour on ABC is the "de facto" branding used for telecasts of the main professional golf tournaments of the PGA Tour on the American Broadcasting Company
(ABC) television network in the United States. ABC broadcast the PGA Tour from 1966 to 2006. From 1962 to 2009, ABC served as the broadcast home of The Open
Championship. The British Open on ABC was the longest-running entertainment program in ABC's history and the last-surviving ABC program to debut in the "circle
a" era. ABC also held the broadcast rights of the US Open from 1966 through 1994. and the PGA Championship from 1965 until 1990.
</item 38>

<item 39>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 39>

<item 40>
Big Brother Naija (season 3)
Big Brother Naija 2018, also known as Big Brother Naija: Double Wahala is the third season of the Nigerian version of the reality show Big Brother. It was
launched on 28 January 2018 on DStv channel 198. Ex-housemate Ebuka Obi - Uchendu from season one as the host.
</item 40>

<item 41>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 41>

<item 42>
Michael Baldwin
Michael Baldwin is a fictional character from the CBS soap opera "The Young and the Restless". The role is portrayed by Christian LeBlanc, originally from
November 26, 1991 to July 7, 1993, and again since April 25, 1997.
</item 42>

<item 43>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 43>

<item 44>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 44>

<item 45>
Len Turner
Len Turner is a former news anchor and reporter who appeared regularly on American local television stations from 1990-2008. From 2006-2008, he was an anchor
and a reporter for News 12 New Jersey, a 24-hour all news channel in the New York City metropolitan area. From 2005-2006, he was a reporter for WTXF, the Fox
Broadcasting station in Philadelphia. In 2005, he received an Emmy Award for coverage of spot news from the National Academy of Television Arts and Sciences. He
also has appeared on the following U.S. television stations: KTVI, St. Louis, WPTV-TV West Palm Beach, Florida, WEAR-TV Pensacola, Florida and WUFT-TV
Gainesville, Florida. His work has appeared on the following national networks: CNN, CNN Headline News, CNN.com, The Weather Channel, Fox News Channel, MSNBC.
His work has appeared on local broadcast stations via these feed services: CNN Newsource, NBC NewsChannel, ABC NewsOne, and Fox News Edge.
</item 45>

<item 46>
New York Giants Radio Network
The New York Giants Radio Network is a broadcast radio network based in New York City, the official radio broadcaster of the New York Giants. The network's
radio broadcasts are currently flagshipped at WFAN, a station owned by CBS Radio. Overflow radio casts air on WCBS, WFAN's corporate sibling
</item 46>

<item 47>
Melbourne
Television shows are produced in Melbourne, most notably Neighbours, Kath & Kim, Winners and Losers, Offspring, Underbelly , House Husbands, Wentworth and Miss
Fisher's Murder Mysteries, along with national news-based programs such as The Project, Insiders and ABC News Breakfast. Melbourne is also known as the game
show capital of Australia; productions such as Million Dollar Minute, Millionaire Hot Seat and Family Feud are all based in Melbourne. Reality television
productions such as Dancing with the Stars, MasterChef, The Block and The Real Housewives of Melbourne are all filmed in and around Melbourne.
</item 47>

<item 48>
The Challenge (TV series)
Later on, however, the series began using hosts: Eric Nies and Mark Long co-hosted a season, and Jonny Moseley and Dave Mirra hosted various seasons before T.J.
Lavin became the show's regular host by the 11th season.
</item 48>

<item 49>
Cash Cab (American game show)
Cash Cab Title card for both Canadian and U.S. versions Genre Game show Created by Adam Wood Presented by Ben Bailey (New York version) Beth Melewski (Chicago
version) Country of origin United States Original language (s) English No. of seasons 6 Production Producer (s) Lion Television Running time 24 -- 26 minutes
Release Original network Discovery Channel Original release December 5, 2005 (2005 - 12 - 05) -- April 18, 2012 (2012 - 04 - 18) Chronology Related shows Cash
Cab External links Official website dsc.discovery.com/fansites/cashcab/cashcab.html
</item 49>

<item 50>
Chasing News
Chasing News with Bill Spadea (formerly Chasing New Jersey and Chasing News) is a news and talk show program broadcast by WWOR-TV, a MyNetworkTV O&O based in
Secaucus, New Jersey and serving New York City, and sister to Fox flagship station WNYW-TV. The program airs nightly at 11 PM on WWOR and is rerun on WNYW and
its sister station, WTXF-TV.
</item 50>

<item 51>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 51>

<item 52>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 52>

<item 53>
The Good Doctor (TV series)
The Good Doctor began airing on September 25, 2017, on ABC in the United States, and on CTV in Canada. Sky Living acquired the broadcast rights for the United
Kingdom and Ireland. Seven Network airs the series in Australia.. Wowow, the largest Japanese private satellite and pay - per - view television network in Japan
acquired the rights to broadcast the series beginning in April 2018.
</item 53>

<item 54>
Real Time with Bill Maher
2015 (2015 - 01 - 09) November 20, 2015 (2015 - 11 - 20) 14 38 January 15, 2016 (2016 - 01 - 15) November 11, 2016 (2016 - 11 - 11) 15 TBA January 20, 2017
(2017 - 01 - 20) TBA
</item 54>

<item 55>
Real Time with Bill Maher
Real Time with Bill Maher is a talk show that airs weekly on HBO, hosted by comedian and political satirist Bill Maher. Much like his previous series
"Politically Incorrect" on Comedy Central and later ABC, "Real Time" features a panel of guests who discuss current events in politics and the media. Unlike the
previous show, guests are usually better versed in the subject matter: more experts such as journalists, professors, and politicians participate in the panel,
and fewer actors and celebrities are included.
</item 55>

<item 56>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 56>

<item 57>
BBC Television
BBC Television returned on 7 June 1946 at 15:00. Jasmine Bligh, one of the original announcers, made the first announcement, saying, 'Good afternoon everybody.
How are you? Do you remember me, Jasmine Bligh?'. The Mickey Mouse cartoon of 1939 was repeated twenty minutes later.[unreliable source?] Alexandra Palace was
the home base of the channel until the early 1950s when the majority of production moved into the newly acquired Lime Grove Studios.[original research?]
</item 57>

<item 58>
The Gossip Game
The Gossip Game is an American reality television series on VH1 that debuted on April 1, 2013, and chronicles the lives of seven media personalities who cover
the urban entertainment market and reside in New York City. Cast member Vivian Billings confirmed via her blog in June 2013 that the series will not be
returning for a second season.
</item 58>

<item 59>
The Big Broadcast
The Big Broadcast is a 1932 American Pre-Code musical comedy film directed by Frank Tuttle and starring Bing Crosby, Stuart Erwin, and Leila Hyams. Based on the
play "Wild Waves" by William Ford Manley, the film is about a radio-singer who becomes a popular hit with audiences, but takes a casual approach to his career.
A casual affair leads to his dismissal, but his career is saved by the station manager who buys the station and gives him his job back. The film co-stars George
Burns and Gracie Allen in supporting roles. "The Big Broadcast" was produced by Paramount Pictures and was the first in a series of four "Big Broadcast" movies.
</item 59>

<item 60>
The Big Arvo
The Big Arvo, originally titled The Big Breakfast, is an Australian television program that was broadcast on the Seven Network from 1999 until 2005. It began in
a morning timeslot under the name of "The Big Breakfast", before moving to the afternoon to make way for "AMV: All Music Video" and "Sunrise". The program was
presented by four hosts, who hosted the show in a large model bus. The program included segments such as "cool job" and "dare" to amuse younger viewers and to
teach viewers who had outgrown "Play School". It appeared in "K-Zone" magazine to celebrate 500 episodes.
</item 60>

<item 61>
Just Men!
Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983. The show starred Betty White, who won an Emmy award for her work
on the show, with Steve Day announcing.
</item 61>

<item 62>
America's Funniest Home Videos
In May 2017, ABC renewed AFV for a 28th season. For the start of the season on October 8, 2017 instead of leading off Sunday nights, it aired Sunday nights at 8
p.m. ET / 7 p.m. CT and was lead into at the start of the season by The Toy Box. During some parts of the holiday season starting on November 26, 2017 and
remaining that way for almost the first two months of 2018 through January 21, 2018 (and final 'repeat / repeat' on February 4, 2018), AFV aired in a 'repeat /
new episode' scheduling format. AFV returned with new episodes in the 7 / 6 central timeslot (still an hour - long on Sunday nights) due to holiday movie
presentations and specials airing on ABC on Sunday nights at 8 / 7 central during the holiday season on December 10, 2017 and then permanently starting on
February 11, 2018. ABC renewed AFV for a 29th season on March 13, 2018.
</item 62>

<item 63>
Whose Line Is It Anyway? (American TV series)
Whose Line Is It Anyway? Genre Comedy Created by Dan Patterson Mark Leveson Presented by Drew Carey Aisha Tyler Starring Ryan Stiles Colin Mochrie Wayne Brady
Country of origin United States Original language (s) English No. of seasons 14 No. of episodes 314 (list of episodes) Production Running time 22 minutes
Production company (s) Hat Trick Productions Warner Bros. Television Angst Productions Warner Horizon Television Release Original network ABC (1998 -- 2004) ABC
Family (2005 -- 2007) The CW (2013 --) Picture format 4: 3 (ABC) HDTV 1080i (The CW) Original release August 5, 1998 (1998 - 08 - 05) -- present Chronology
Related shows Whose Line Is It Anyway? (UK TV series) External links Website
</item 63>

<item 64>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 64>

<item 65>
Real Time with Bill Maher
2009 (2009 - 02 - 20) October 16, 2009 (2009 - 10 - 16) 8 25 February 19, 2010 (2010 - 02 - 19) November 12, 2010 (2010 - 11 - 12) 9 35 January 14, 2011 (2011 -
01 - 14) November 11, 2011 (2011 - 11 - 11) 10 35 January 13, 2012 (2012 - 01 - 13) November 16, 2012 (2012 - 11 - 16) 11 35 January 18, 2013 (2013 - 01 - 18)
November 22, 2013 (2013 - 11 - 22) 12 35 January 17, 2014 (2014 - 01 - 17) November 21, 2014 (2014 - 11 - 21) 13 35 January 9, 2015 (2015 - 01 - 09) November
20,
</item 65>

<item 66>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 66>

<item 67>
CBC Television
With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
</item 67>

<item 68>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 68>

<item 69>
Taxi Orange
Taxi Orange was an alternative to the "Big Brother" reality show, quite popular in Austria. It was broadcast by the public television channel ORF. The idea,
like "Big Brother", was to lock up a group of people in a closed environment, only allowed to leave in an orange taxi, so they were still able to interact with
the world outside.
</item 69>

<item 70>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 70>

<item 71>
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 71>

<item 72>
CBC Television
Private CBC affiliates are not as common as they were in the past, as many such stations have been purchased either by the CBC itself or by Canwest Global or
CHUM Limited, respectively becoming E! or A-Channel (later A, now CTV Two) stations. One private CBC affiliate, CHBC-TV in Kelowna, joined E! (then known as CH)
on February 27, 2006. When a private CBC affiliate reaffiliates with another network, the CBC has normally added a retransmitter of its nearest O&O station to
ensure that CBC service is continued. However, due to an agreement between CHBC and CFJC-TV in Kamloops, CFJC also disaffiliated from the CBC on February 27,
2006, but no retransmitters were installed in the licence area. Former private CBC affiliates CKPG-TV Prince George and CHAT-TV Medicine Hat disaffiliated on
August 31, 2008 and joined E!, but the CBC announced it will not add new retransmitters to these areas. Incidentally, CFJC, CKPG and CHAT are all owned by an
independent media company, Jim Pattison Group.
</item 72>

<item 73>
BBC Television
The domestic TV BBC television channels are broadcast without any commercial advertising and collectively they account for more than 30% of all UK viewing. The
services are funded by a television licence.
</item 73>

<item 74>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 74>

<item 75>
CNBC Tonight
CNBC Tonight is a weeknight business news programme broadcast live from 1800 - 2000 HK/SG/TWN time on CNBC Asia from 16 February 2005 to 16 December 2005. It
took the timeslot vacated by 3 former CNBC Asia programmes, "Business Center", "The Asian Wall Street Journal" and "e". The two-hour programme combined the mix
of Asian and global news headlines, corporate news and personal finance. It also featured upscale lifestyle features on travel, health, food and leisure. CNBC
Tonight was co-hosted by May Lee and Teymoor Nabili.
</item 75>

<item 76>
Barney Miller
Barney Miller is an American sitcom set in a New York City Police Department police station on East 6th St in Greenwich Village. The series was broadcast from
January 23, 1975, to May 20, 1982, on ABC. It was created by Danny Arnold and Theodore J. Flicker. Noam Pitlik directed the majority of the episodes.
</item 76>

<item 77>
RuPaul's Drag Race (season 6)
RuPaul's Drag Race Season 6 Broadcast from February 24 (2014 - 02 - 24) -- May 19, 2014 (2014 - 05 - 19) Judges RuPaul Michelle Visage Santino Rice Host (s)
RuPaul Broadcaster Logo Competitors 14 Winner Bianca Del Rio Origin New York, NY Runner - up Adore Delano Courtney Act Chronology ◀ Season 6 ▶
</item 77>

<item 78>
List of longest-running United States television series
CBS November 14, 1979 April 30, 1980 PBS February 9, 1981 May 6, 1981 CBS December 1, 1981 January 29, 1989 ABC April 30, 1989 April 23, 1995 CBS December 10,
1995 April 24, 2011 ABC November 27, 2011 April 20, 2014 Hallmark Channel November 30, 2014 present 66 years 66 Today (NBC News) NBC January 14, 1952 present
15,785 + Longest - running morning show. 65 years 63 ABC World News Tonight (ABC News) ABC September 1953 present 15,722 + 64 years 62 The Tonight Show NBC
September 27, 1954 present 12,237 World's longest - running talk show 63 years 62 Face the Nation (CBS News) CBS November 7, 1954 present 62 years 61 It Is
Written Syndicated March 1, 1956 present Longest - running religious television program to broadcast in color.
</item 78>

<item 79>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 79>

<item 80>
Anthony Bourdain: Parts Unknown
Anthony Bourdain: Parts Unknown is an American travel and food show on CNN which premiered on April 14, 2013. In the show, Anthony Bourdain travels the world
uncovering lesser-known places and exploring their cultures and cuisine. The show won ten Primetime Emmy Awards out of 31 nominations, as well as a 2013 Peabody
Award. The digital series Explore Parts Unknown, an editorial partnership with Roads & Kingdoms, won a Primetime Emmy Award for Outstanding Short Form
Nonfiction or Reality Series. Parts Unknown aired the last collection of episodes on CNN in the autumn of 2018. The series finale, titled "Lower East Side" —
bringing Bourdain's culinary travelogue full circle back to Bourdain's hometown of New York — aired November 11, 2018.
</item 80>

<item 81>
The Challenge (TV series)
The Challenge (originally known as Road Rules: All Stars, followed by Real World / Road Rules Challenge) is a reality game show on MTV that is spun off from the
network's two reality shows, Real World and Road Rules. It features alumni from these two shows, in addition to first - time cast members called 'Fresh Meat',
alumni from Are You the One?, and relatives of these cast members called 'Bloodlines', competing against one another for a cash prize. The Challenge is
currently hosted by T.J. Lavin. The series premiered on June 1, 1998. The title of the show was originally Road Rules: All Stars before it was renamed Real
World / Road Rules Challenge by the show's 2nd season, then later abridged to simply The Challenge by the show's 19th season. The series initially used no hosts
but instead a former cast member who had been kicked off his or her season, providing assignments as ``Mr. ''or`` Ms. Big'' (David ``Puck ''Rainey, David
Edwards, and Gladys Sanabria served this role).
</item 81>

<item 82>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 82>

<item 83>
Mobil 1 The Grid
Mobil 1 The Grid is a motorsport magazine show, which airs on Channel 4 in the United Kingdom on Saturday mornings (the first six episodes were shown on Friday
nights), and is repeated during the following week on Motors TV. It is also broadcast on CBS Sports Network in North America, and Fox Sports 3 in Latin America.
The show is narrated by Eddy Temple-Morris and Charlie Brougham, and supported by lubricant Mobil 1. It is produced by Sunset + Vine. The show first aired in
March 2009, and there were 26 weekly shows during the first year. In 2013, this increased to 30 episodes supported, by a new website which hosts exclusive
online features.
</item 83>

<item 84>
Better Living TV Theater
Better Living TV Theater was an early American television program originally broadcast on ABC and later on the now defunct DuMont Television Network. The
documentary series, featuring moderator Fischer Black, ran from 1953 to 1954. The ABC version was a summer replacement series which aired on Sunday afternoons.
The final ABC broadcast occurred on August 16, 1953.
</item 84>

<item 85>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 85>

<item 86>
@Seven
At Seven, commonly stylised as @Seven, was a New Zealand comedy show where Petra Bagust and other comedians present the "real news" from the last 24 hours from
New Zealand and the rest of the world. The show replaced "Campbell Live", a New Zealand current-affairs program for the Summer Holidays in 2009/2010 whilst
"Campbell Live" took a break. "@Seven" finished for the 2009/2010 summer holiday break on 22 January 2010 and was replaced with the normal TV3 7pm show,
"Campbell Live". "@Seven" did not return the following summer break instead TV3 screened re-runs of "Modern Family".
</item 86>

<item 87>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 87>

<item 88>
ABC World News Tonight
ABC World News Tonight (titled as ABC World News Tonight with David Muir for its weeknight broadcasts since September 2014 and simply ABC World News Tonight for
its weekend broadcasts) is the flagship daily evening television news program of ABC News, the news division of the American Broadcasting Company (ABC)
television network in the United States. Since 2014, the program's weekday broadcasts have been anchored by David Muir. Cecilia Vega and Tom Llamas rotated as
anchors of the Saturday editions and Sunday editions until Llamas was named sole weekend anchor in January 2017.
</item 88>

<item 89>
Free Sh!t Men
Free Sh!t Men is a TV reality show devised by Stephen Wools and Josh Lefers that originated in the Melbourne, Australia. The show is produced by Channel V
Australia, Big Dog Productions and WTFN. The show is known for its stunts, reality and comedic premises.
</item 89>

<item 90>
Premier League
The Premier League is particularly popular in Asia, where it is the most widely distributed sports programme. In Australia, Fox Sports broadcasts almost all of
the season's 380 matches live, and Foxtel gives subscribers the option of selecting which Saturday 3pm match to watch. In India, the matches are broadcast live
on STAR Sports. In China, the broadcast rights were awarded to Super Sports in a six-year agreement that began in the 2013–14 season. As of the 2013–14 season,
Canadian broadcast rights to the Premier League are jointly owned by Sportsnet and TSN, with both rival networks holding rights to 190 matches per season.
</item 90>

<item 91>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 91>

<item 92>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 92>

<item 93>
Big Brother 19 (American season)
Following Mark's eviction, the HouseGuests were splattered in the Everyone's A Wiener Head of Household competition. In this competition, HouseGuests must brace
themselves with handholds and footholds inside their hot dog bun. The last HouseGuest standing will be the new Head of Household. Jason was the winner. For
being the first two people to drop in the Head of Household competition, Kevin and Matt became Have - Nots for the week. On Day 66, the Tree of Temptation
turned red. However, nobody accepted the temptation. On Day 66, Jason nominated Matt and Raven, with Matt as the target. On Day 67, Jason, Matt, Raven, Josh,
Paul, and Kevin went on the lookout in the Hide and Go Veto Power of Veto competition. In this competition, HouseGuests had three minutes to individually hide
their locked veto card in the House. Then, one at a time, HouseGuests entered the House and had one minute to attempt to find a veto card.
</item 93>

<item 94>
CBC Television
On August 18, 2011, the CRTC issued a decision that allows CBC's mandatory market rebroadcasting transmitters in analogue to remain on-air until August 31,
2012. Before that deadline, CBC's licence renewal process would take place and CBC's digital transition plans would be examined as part of that process. The
requirement remains for all of CBC's full-power transmitters occupying channels 52 to 69 to either relocate to channels 2 to 51 or become low-power
transmitters. In some cases, CBC has opted to reduce the power of existing transmitters to low-power transmitters, which will result in signal loss for some
viewers.
</item 94>

<item 95>
MLB Tonight
MLB Tonight is the signature program that airs on MLB Network and is simulcast on MLB Network Radio. The show offers complete coverage of all Major League
Baseball games from 6pm ET till 1am ET during the regular season, and gives news from all 30 MLB teams during the offseason. It is taped live in Studio 3 of the
MLB Network facility in Secaucus, New Jersey, but also features segments taped in Studio 42. The program aired from the beginning of Spring Training to the end
of the World Series and was replaced in the offseason by "Hot Stove", until it started to air in the offseason, and "Hot Stove" became MLB Network's weekday
morning show. The show won the Sports Emmy Award for best Daily Outstanding Studio Show for 2010, 2011, 2012, 2014 and 2015.
</item 95>

<item 96>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 96>

<item 97>
NHL on ABC
The NHL on ABC is the branding formerly used for broadcasts of National Hockey League (NHL) games televised on the American Broadcasting Company (ABC) in the
United States. The network first broadcast NHL games during the 1992–93 season under a time-buy agreement with ESPN; ABC resumed regular season game telecasts
on February 6, 2000, as part of a joint contract with ESPN that also gave ABC the rights to select games from each round of the Stanley Cup playoffs.
</item 97>

<item 98>
Fox Sports West and Prime Ticket
Fox Sports West and Prime Ticket are American regional sports networks owned by The Walt Disney Company, and operate as Fox Sports Networks affiliates. The
channels broadcast regional coverage of professional and collegiate sports events in California, focusing primarily on professional sports teams based in the
Greater Los Angeles area. Fox Sports West and Prime Ticket maintain general offices and studios based at the Staples Center in Downtown Los Angeles.
</item 98>
=== END ITEM id=37a4060b1669dac7 ===

=== ITEM id=97193deff8f2a5c2 ===
Gold sentences and facts:
Sentence 0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 0.0: Sno*Drift is a rally racing event held annually in Montmorency County, Michigan.
  Fact 0.1: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 0.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 0.3: Sno*Drift is currently organized into three distinct rallies.
  Fact 0.4: The three Sno*Drift rallies are the national championship event covering both days of rallying, and two regional rally events each covering one of the two days.
  Fact 0.5: Competitors may be entered in any or all of the Sno*Drift events simultaneously.
Sentence 1: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 1.0: The largest municipality in Georgia by population is Atlanta, with 420,003 residents.
  Fact 1.1: The smallest municipality in Georgia by population is Edge Hill, with 24 residents.
  Fact 1.2: The largest municipality in Georgia by land area is Augusta, a consolidated city-county.
  Fact 1.3: Augusta spans 302.47 sq mi (783.4 km).
  Fact 1.4: Edge Hill is tied for the smallest municipality in Georgia by land area, at 0.18 sq mi (0.47 km).
  Fact 1.5: Santa Claus is tied for the smallest municipality in Georgia by land area, at 0.18 sq mi (0.47 km).
Sentence 2: Washington State Prison is located in Davisboro in Washington County, Georgia. It is a facility for a maximum of 1548 adult male inmates at minimum and medium security. It is a part of the Georgia Department of Corrections.
  Fact 2.0: Washington State Prison is located in Davisboro in Washington County, Georgia.
  Fact 2.1: Washington State Prison is a facility for a maximum of 1548 adult male inmates.
  Fact 2.2: Washington State Prison is a facility at minimum and medium security.
  Fact 2.3: Washington State Prison is part of the Georgia Department of Corrections.
Sentence 3: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 3.0: Alpena Power Company is a public utility company.
  Fact 3.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 3.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 3.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 3.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 3.5: Alpena Power Company was founded in 1881.
  Fact 3.6: Alpena Power Company was founded by George N. Fletcher.

Retrieved items:
<item 1>
Holcomb, Washington
Holcomb is a small unincorporated community on Highway 6 in Pacific County, Washington, United States, about 6 miles southeast of Raymond. It was founded as a
stop on the Northern Pacific Railroad line and named after a company official.
</item 1>

<item 2>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 2>

<item 3>
Esperance, Washington
Esperance is a census-designated place (CDP) in Snohomish County, Washington, United States. Esperance is an enclave of the city of Edmonds, WA. The population
was 3,601 at the 2010 census.
</item 3>

<item 4>
Washington State Prison
Washington State Prison is located in Davisboro in Washington County, Georgia. It is a facility for a maximum of 1548 adult male inmates at minimum and medium
security. It is a part of the Georgia Department of Corrections.
</item 4>

<item 5>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 5>

<item 6>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 6>

<item 7>
Susie, Washington
Susie is an unincorporated community in Benton County, Washington, United States, located approximately 25 miles southwest of Othello on the Hanford Nuclear
Reservation.
</item 7>

<item 8>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 8>

<item 9>
College Place, Washington
College Place is a city in Walla Walla County, Washington, United States next to Walla Walla, Washington. The population was 8,765 at the time of the 2010
census.
</item 9>

<item 10>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 10>
=== END ITEM id=97193deff8f2a5c2 ===
