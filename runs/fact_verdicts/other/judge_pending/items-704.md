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

=== ITEM id=ed664f76e0c906e8 ===
Gold sentences and facts:
Sentence 0: The 1997 European Athletics Junior Championships were held in Ljubljana, Slovenia on July 24–27.
  Fact 0.0: The 1997 European Athletics Junior Championships were held in Ljubljana, Slovenia.
  Fact 0.1: The 1997 European Athletics Junior Championships were held on July 24-27.
Sentence 1: Ljubljana (] , ] ; also known by other, historical names) is the capital and largest city of Slovenia.
  Fact 1.0: Ljubljana is the capital of Slovenia.
  Fact 1.1: Ljubljana is the largest city of Slovenia.
  Fact 1.2: Ljubljana is also known by other, historical names.

Retrieved items:
<item 1>
Athletics at the 2002 Asian Games
Athletics was contested from October 7 to October 14 at the 2002 Asian Games in Busan Asiad Main Stadium, Busan, South Korea.

 A total of 460 athletes (comprising 281 men and 179 women) from 39 nations took part in the competition.

 Afghanistan, Bhutan, Brunei, Laos and Maldives were the only nations without a representative in the events.
</item 1>

<item 2>
European 10,000m Cup
The European 10,000m Cup is an annual 10,000 metres race for European athletes which was first held in 1997.

 The competition is organised by the European Athletics Association and first began as the European 10000 Metres Challenge after the event was removed from the
European Cup programme.

 The competition has roots in the Iberian 10,000 metres Championships – a competition between Spanish and Portuguese athletes that was held between 1991 and
1996 – and the first five editions of the European 10000 Metres Challenge were held in the Iberian Peninsula.

 The event was first held under its current title in 2005.
</item 2>

<item 3>
1996 IPB Czech Indoor – Doubles
Jonas Björkman and Javier Frana was the defending champions but did not compete that year.
</item 3>

<item 4>
Kevin Mayer
Kevin Mayer (] , ] or ] , born 10 February 1992) is a French athlete specializing in combined events.

 A native of Drôme in southeast France, Mayer excelled in combined events from a young age; highlights from his youth career include winning gold medals in the
octathlon at the 2009 World Youth Championships and in the decathlon at the 2010 World Junior Championships and at the 2011 European Athletics Junior
Championships, establishing a new national junior record at the latter.
</item 4>

<item 5>
2015 European Athletics Junior Championships
The 2015 European Athletics Junior Championships were the 23rd edition of the biennial European U20 athletics championships.

 They were held in Eskilstuna, Sweden from 16 July to 19 July.
</item 5>

<item 6>
1997 European Athletics Junior Championships
The 1997 European Athletics Junior Championships were held in Ljubljana, Slovenia on July 24–27.
</item 6>

<item 7>
Ljubljana
Ljubljana (] , ] ; also known by other, historical names) is the capital and largest city of Slovenia.

 It has been the cultural, educational, economic, political, and administrative center of independent Slovenia since 1991.

 Its central geographic location within Slovenia, transport connections, concentration of industry, scientific and research institutions, and cultural tradition
are contributing factors to its leading position.
</item 7>

<item 8>
1976 Italian Open (tennis)
The 1976 Italian Open was a combined men's and women's tennis tournament that was played by men on outdoor clay courts at the Foro Italico in Rome, Italy.

 The men's tournament was part of the 1976 Commercial Union Assurance Grand Prix while the women's tournament was part of the 1976 Virginia Slims World
Championship Series.

 The tournament was held from May 23 through May 30, 1976.

 The singles titles were won by Third-seeded Adriano Panatta and Mima Jaušovec.

 In his first-round match Panatta survived 11 match points against Kim Warwick.
</item 8>

<item 9>
European Athletics U20 Championships
The European Athletics U20 Championships (formerly named the European Athletics Junior Championships up to 2015) are the European championships for athletes who
are 19 years of age or under, which is the age range recognised by the IAAF as junior athletes.

 The event is currently organized by the European Athletic Association.
</item 9>

<item 10>
1964 European Junior Games
The 1964 European Junior Games was the first edition of the biennial athletics competition for European athletes aged under twenty.

 It was an unofficial competition without sanction from the European Athletic Association.

 The event was held at the 10th-Anniversary Stadium in Warsaw, Poland.

 The competition eventually led to the creation of the European Athletics Junior Championships in 1970.
</item 10>

<item 11>
Eliška Drahotová
Eliška Drahotová (] ; born 22 July 1995, Rumburk, Czech Republic) is a Czech athletics competitor in racewalking and road cycling, like her twin sister, Anežka.

 She won the bronze medal in the 2013 European Athletics Junior Championships, while her twin sister Anežka Drahotová took the gold.

 Her global debut in cycling also came that year at the 2013 UCI Road World Championships.

 There she placed 34th in the junior time trial.
</item 11>

<item 12>
Amela Terzić
Amela Terzić (Serbian Cyrillic: Амела Терзић, born 2 January 1993 in Priboj, FR Yugoslavia) is a Serbian middle-distance runner.

 She won two gold medals at 2011 European Athletics Junior Championships in Tallinn and was the junior champion at the 2012 European Cross Country
Championships.

 She has also been a medallist in the 1500 metres at the World Junior and World Youth Championships and a gold medalist at the 2013 European U23 Championship.
</item 12>

<item 13>
Micom Film and TV Productions
MICOM Film and TV Productions was established in 1989 by Sreco Mihelcic in a Former Yugoslavian republic Slovenia.

 In the early 90' company joined two sons, Matjaz Mihelcic - Program director, Producer and Vasja Mihelcic - technical director and Executive Producer.

 MICOM was in 1990s the leading Slovenian creative house, producing TV shows for youth, popular entertainment TV shows and discovered many new TV concepts.

 Micom discovered many talents, different creative people and gave them possibility to express themselves.

 The most popular TV shows were: Lahkih nog naokrog (educational youth TV series), Cari zacimb (entertaining cooking TV series), Razpoke v casu (fantasy TV
series).

 They also produced documentary movies.

 One of them got in 1996 internationally release - Fight for the river and it's distributed by International Historic Films.

.

 In the beginning of 2000 company joined Marjana Mihelcic.

 It was a family based company with long tradition in show and entertainment business.
</item 13>

<item 14>
Joris Keizer
Joris Gerhard Keizer (born 26 January 1979, in Hengelo) is a retired butterfly swimmer from the Netherlands, who competed for his native country at two
consecutive Summer Olympics, starting in 2000 in Sydney, Australia.

 There he was eliminated in the semifinals of the 100m butterfly, and finished in fourth place with the men's 4×100 medley relay team.

 A year earlier, Keizer won the bronze medal in the 50m butterfly at the 1999 FINA Short Course World Championships.

 He retired from the sport after a disappointing appearance at the 2004 Summer Olympics in Athens, Greece.
</item 14>

<item 15>
1999 Croatian Bol Ladies Open – Doubles
The 1999 Croatian Bol Ladies Open – Doubles was the doubles event of the sixth edition of the Croatian Bol Ladies Open, a WTA Tier IV tournament and the most
prestigious women's tennis tournament held in Croatia.

 Laura Montalvo and Paola Suárez were the defending champions, Montalvo having won the last three doubles competitions in Bol, but neither competed this year.
</item 15>

<item 16>
Minority languages of Montenegro
European Charter for Regional or Minority Languages entered into force in Montenegro in June 2006, following the independence of Montenegro from the State Union
of Serbia and Montenegro on 3 June 2006.

 Constitution of Montenegro from 2007 states that Montenegrin language is official language of country, while Bosnian, Croatian, Serbian and Albanian are
languages in official use.

 The Constitution states that languages in official use are those of groups that form at least 1% of the population of Montenegro, as per 2003 population
census.

 The Law on National Minorities specifies that the percentage of members of national minorities in total population of the local government should be 15% in
order for their language and script to be introduced in official use.

 Media whose founder is Montenegro government are obliged to broadcast news, cultural, educational, sports and entertainment programs in minority languages.

 Minorities and their members have the right to education in their language in regular and vocational education.
</item 16>

<item 17>
Ioan Silviu Suciu
Ioan Silviu Suciu (born 24 November 1977 in Sibiu) is a retired Romanian artistic gymnast.

 His best event was the pommel horse.

 One of his closest rivals was his team mate and pommel horse Olympic champion Marius Urzică, who was defeated by Suciu in Ljubljana, 2004, when the latter won
the title while Urzică took 8th place.

 Suciu is an Olympic bronze medalist with the team, a silver world medalist on pommel horse and a six-time European medalist (pommel horse, vault and team).

 Suciu was one of the key team members of the Romanian gymnastics team for several years contributing to the 2004 Olympic team bronze medal and three
continental team medals (two gold and one silver).

 He also placed fourth all around at the 2004 Olympic Games.
</item 17>

<item 18>
Micom Film and TV Productions
It was a family based company with long tradition in show and entertainment business.

 Micom produced around 30.000 minutes of program for National TV Slovenia and other media.

 In 2002 company stopped producing because of the tragedy in the family.

 Both sons went separate way and build their own Film and TV production house.
</item 18>

<item 19>
1968 European Junior Games
The 1968 European Junior Games was the third edition of the biennial athletics competition for European athletes aged under twenty.

 It was the final edition of the competition under that name and was succeeded by the European Athletics Junior Championships in 1970.

 The event was held in Leipzig, part of the German Democratic Republic at that time.

 The competition was mainly between Eastern European countries, with Belgium, Austria, Netherlands and Greece being present from the west.
</item 19>

<item 20>
Tosin Oke
Tosin Oke (born 1 October 1980 in London, England) is a Nigerian track and field athlete, who competes in the triple jump.

 Born a dual national, he initially competed for Great Britain.

 He set the current UK junior indoor record and was 1 cm shy of the outdoor junior record.

 He was the 1999 European Athletics Junior Championships Champion, and came 5th at the 2002 Commonwealth Games.

 After multiple indoor and outdoor UK titles, he later switched to compete for Nigeria.

 Since competing for Nigeria he has won back-to-back African Championships in Athletics titles and the Commonwealth Games championship and is the current
All-Africa Games Champion.

 At the 2012 Summer Olympics Oke finished seventh in the triple jump final, the best Nigerian result of the Games.
</item 20>
=== END ITEM id=ed664f76e0c906e8 ===

=== ITEM id=2cd8c75653b1ccc5 ===
Gold sentences and facts:
Sentence 0:  The first edition was written by J. Eric Holmes based on Gary Gygax and Dave Arneson's original work.
  Fact 0.0: The first edition was written by J. Eric Holmes.
  Fact 0.1: The first edition was based on the original work of Gary Gygax and Dave Arneson.
Sentence 1: John Eric Holmes M.D. (February 16, 1930 – March 20, 2010) was an associate professor of neurology at the University of Southern California School of Medicine, an author and promoter of fantasy role-playing games, a noted fan and enthusiast of Edgar Rice Burroughs, and an American writer of non-fiction, fantasy and science fiction.
  Fact 1.0: John Eric Holmes M.D. was born on February 16, 1930.
  Fact 1.1: John Eric Holmes M.D. died on March 20, 2010.
  Fact 1.2: John Eric Holmes M.D. was an associate professor of neurology at the University of Southern California School of Medicine.
  Fact 1.3: John Eric Holmes M.D. was an author and promoter of fantasy role-playing games.
  Fact 1.4: John Eric Holmes M.D. was a noted fan and enthusiast of Edgar Rice Burroughs.
  Fact 1.5: John Eric Holmes M.D. was an American writer of non-fiction, fantasy and science fiction.

Retrieved items:
<item 1>
Dungeons &amp; Dragons Basic Game
The Dungeons & Dragons Basic Game is an introductory version of "Dungeons & Dragons" ("D&D") role-playing game packaged in the form of a board game.

 The original game was released in 2004 by Wizards of the Coast and was designed by Jonathan Tweet, one of the "D&D" 3rd edition designers.

 A new version of this game was released in September 2006.
</item 1>

<item 2>
The Keep on the Borderlands
The Keep on the Borderlands is a "Dungeons & Dragons" module by Gary Gygax, first printed in December 1979.

 In it, player characters are based at a keep and investigate a nearby series of caves that are filled with a variety of monsters.

 It was designed to be used with the "Dungeons & Dragons Basic Set", and was included in the 1979–1982 editions of the "Basic Set".

 It was designed for people new to "Dungeons & Dragons".
</item 2>

<item 3>
Dungeons &amp; Dragons Companion Set
The Dungeons & Dragons Companion Set is an expansion boxed set for the "Dungeons & Dragons" ("D&D") fantasy role-playing game.

 It was first published in 1984 as an expansion to the "Dungeons & Dragons Basic Set".
</item 3>

<item 4>
The Dungeons & Dragons Basic Set, first published in 1977 and revised by Holmes, Moldvay, Cook, and Mentzer, inspired several expansions and beginner products.
These include the Companion Set (1984), Master Rules (1985), and Immortals Rules (1986); the 1991 New Easy-to-Master Game replaced the Basic Set. Beginner
adventures included Gygax’s Keep on the Borderlands (1979) and Moldvay’s partially developed, low-level
</item 4>

<item 5>
Dungeons &amp; Dragons Master Rules
Dungeons & Dragons Master Rules is an expansion boxed set for the "Dungeons & Dragons" ("D&D") fantasy role-playing game.

 It was first published in 1985 as an expansion to the "Basic Set".
</item 5>

<item 6>
Dungeons &amp; Dragons Basic Set
The Dungeons & Dragons Basic Set is a set of rulebooks for the "Dungeons & Dragons" ("D&D") fantasy role-playing game.

 First published in 1977, it saw a handful of revisions and reprintings.

 The first edition was written by J. Eric Holmes based on Gary Gygax and Dave Arneson's original work.

 Later editions were edited by Tom Moldvay, Dave Cook, and Frank Mentzer.
</item 6>

<item 7>
GURPS Basic Set
GURPS Basic Set is a hard-bound two volume set written by Steve Jackson, Sean M. Punch, and David L. Pulver.

 The first edition "GURPS Basic Set" was published in 1986.
</item 7>

<item 8>
Charles Leslie Wrenn
Charles Leslie Wrenn (1895–1969) was a British scholar.

 He became Rawlinson and Bosworth Professor of Anglo-Saxon at the University of Oxford in 1945, the successor in the chair of J.R.R. Tolkien, and held the
position until 1963.

 Wrenn was a Fellow of Pembroke College, Oxford.

 He was also a member of the Oxford literary discussion group known as the "Inklings", which included C. S. Lewis and Tolkien.

 Some of the work published by Wrenn includes "The English Language" (1949), "A Study of Old English Literature" (1967)"," and "An Old English Grammar," written
with Randolph Quirk (1955, rev. 1957).

 His literary interests were primarily comparative literature and later poets including T. S. Elliot.
</item 8>

<item 9>
Dr. William and Elizabeth Blackburn House
The Dr. William and Elizabeth Blackburn House is an historic two-story wooden house located at 219 South Tyler Avenue in Pierre, South Dakota.

 Designed in the Stick or Eastlake style of Queen Anne style architecture, it was built in 1883 by local banker and real estate speculator, H. O. Fishback.

 In 1887, it was bought by the Rev. Dr. William Maxwell Blackburn and his wife, Elizabeth Powell Blackburn, who had come to Pierre from Grand Forks, North
Dakota, where he had been president of the University of North Dakota.

 Dr. Blackburn, a Presbyterian minister, scholar and author became the founding president of the Presbyterian University of Southern Dakota, which later became
Pierre University and served as such until his death in 1898.

 Following his death, Pierre University was relocated to Huron, where it became Huron University.

 Later owners include C. B. Billinghurst, local newspaper publisher, and Harold King and his wife Irma E. King.

 The Kings ran a grocery store and he was a local politician while she was a poet.
</item 9>

<item 10>
John Eric Holmes
John Eric Holmes M.D. (February 16, 1930 – March 20, 2010) was an associate professor of neurology at the University of Southern California School of Medicine,
an author and promoter of fantasy role-playing games, a noted fan and enthusiast of Edgar Rice Burroughs, and an American writer of non-fiction, fantasy and
science fiction.

 His father, Wilfred "Jasper" Holmes was also a writer of adventure stories under the pen name Alec Hudson.

 His writings appeared under his full name and under variants such as Eric Holmes and J. Eric Holmes and the pen name Sidney Leland.
</item 10>

<item 11>
Castle Ravenloft Board Game
Castle Ravenloft Board Game is a 2010 board game published by Wizards of the Coast.

 It was the first game released in the Dungeons & Dragons Adventure System board game series.
</item 11>

<item 12>
Duncan Haldane
Frederick Duncan Michael Haldane {'1': ", '2': ", '3': ", '4': "} (born 14 September 1951), known as F. Duncan Haldane, is a British born physicist who is
Eugene Higgins Professor of Physics at the physics department of Princeton University, and a Distinguished Visiting Research Chair at Perimeter Institute for
Theoretical Physics.

 He won the 2016 Nobel Prize in Physics with David J. Thouless and John Michael Kosterlitz.
</item 12>

<item 13>
Dungeons &amp; Dragons Game (1991 boxed set)
The New Easy-to-Master Dungeons & Dragons Game is an introductory set for the "Dungeons & Dragons" fantasy role-playing game, published by TSR, Inc. in 1991.

 It was a replacement for the previous "Dungeons & Dragons Basic Set", serving to introduce new players to the game, using the rule set previously established.
</item 13>

<item 14>
University of Delaware
The University of Delaware (colloquially "UD") is the largest university in Delaware.

 The main campus is in Newark, with satellite campuses in Dover, Wilmington, Lewes, and Georgetown.

 It is considered a large institution with approximately 18,500 undergraduate and 4,500 graduate students. UD is a privately governed university which receives
public funding for being a land-grant, sea-grant, space-grant and urban-grant state-supported research institution.
</item 14>

<item 15>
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
</item 15>

<item 16>
H. G. Wood
Herbert George Wood (2 September 1879 – 9 March 1963), best known as H. G. Wood was a British theologian and academic.

 He was a lecturer in the New Testament from 1910 to 1940 at Woodbrooke College.

 At the University of Birmingham, he was the first Edward Cadbury Professor of Theology, holding the chair from 1940 to 1946, and was also Dean of the Faculty
of Arts from 1943 to 1946.
</item 16>

<item 17>
Dalhousie University
Dalhousie University (commonly known as Dal) is a public research university in Nova Scotia, Canada, with three campuses in Halifax, a fourth in Bible Hill, and
medical teaching facilities in Saint John, New Brunswick.

 Dalhousie offers more than 4,000 courses and 180 degree programs in twelve undergraduate, graduate, and professional faculties.

 The university is a member of the U15, a group of research-intensive universities in Canada.
</item 17>

<item 18>
The entries profile scholars, writers, artists, and literary groups. Wale Adebanwi became Oxford’s first Black African Rhodes Professor. Naturalist Witmer Stone
led major ornithological organizations, worked at Philadelphia’s Academy of Natural Sciences, and wrote landmark works on New Jersey plants and Cape May birds.
Oxford’s Inklings included Colin Hardie, Charles Leslie Wrenn, Adam Fox, and Roger Lancelyn Green; Bolton’s Eagle Street College celebrated Walt Whitman. Other
figures include R
</item 18>

<item 19>
The text profiles diverse educational and related institutions worldwide. Highlights include Berat University (Albania), founded in 2009 and expanding to four
faculties; Rotman (Toronto), established in 1950; Auburn, Arizona, Debrecen, Copenhagen, Dalhousie and other research universities; specialist schools such as
Falmouth and Aalborghus; and private or state colleges across Ghana, Malaysia, Norway, Pakistan and elsewhere. It also covers Syracuse sororities, a
</item 19>

<item 20>
Dungeons &amp; Dragons Immortals Rules
Dungeons & Dragons Immortals Rules, written by Frank Mentzer, is a boxed set for the "Dungeons & Dragons" ("D&D") fantasy role-playing game first published by
TSR in 1986 as an expansion to the "Basic Set".
</item 20>
=== END ITEM id=2cd8c75653b1ccc5 ===

=== ITEM id=c28e392bebdd8074 ===
Gold sentences and facts:
Sentence 0: Callability -- Some bonds give the issuer the right to repay the bond before the maturity date on the call dates ; see call option . These bonds are referred to as callable bonds . Most callable bonds allow the issuer to repay the bond at par . With some bonds , the issuer has to pay a premium , the so - called call premium . This is mainly the case for high - yield bonds . These have very strict covenants , restricting the issuer in its operations . To be free from these covenants , the issuer can repay the bonds early , but only at a high cost .
  Fact 0.0: Some bonds give the issuer the right to repay the bond before the maturity date on the call dates.
  Fact 0.1: Bonds that give the issuer this right are referred to as callable bonds.
  Fact 0.2: Most callable bonds allow the issuer to repay the bond at par.
  Fact 0.3: With some bonds, the issuer has to pay a premium, called the call premium.
  Fact 0.4: Call premiums are mainly the case for high-yield bonds.
  Fact 0.5: High-yield bonds have very strict covenants that restrict the issuer in its operations.
  Fact 0.6: To be free from these covenants, the issuer can repay high-yield bonds early.
  Fact 0.7: Repaying high-yield bonds early to be free from covenants is possible only at a high cost.

Retrieved items:
<item 1>
Bond (finance)
See IO ( Interest Only ) and PO ( Principal Only ) . High - yield bonds ( junk bonds ) are bonds that are rated below investment grade by the credit rating
agencies . As these bonds are riskier than investment grade bonds , investors expect to earn a higher yield . Convertible bonds let a bondholder exchange a bond
to a number of shares of the issuer 's common stock . These are known as hybrid securities , because they combine equity and debt features . Exchangeable bonds
allows for exchange to shares of a corporation other than the issuer . Inflation - indexed bonds ( linkers ) ( US ) or Index - linked bond ( UK ) , in which the
principal amount and the interest payments are indexed to inflation . The interest rate is normally lower than for fixed rate bonds with a comparable maturity (
this position briefly reversed itself for short - term UK bonds in December 2008 ) . However , as the principal amount grows , the payments increase with
inflation . The United Kingdom was the first sovereign issuer to issue inflation linked gilts in the 1980s . Treasury Inflation - Protected Securities ( TIPS )
and I - bonds are examples of inflation linked bonds issued by the U.S.
</item 1>

<item 2>
Bond (finance)
Bonds and stocks are both securities , but the major difference between the two is that ( capital ) stockholders have an equity stake in a company ( that is ,
they are owners ) , whereas bondholders have a creditor stake in the company ( that is , they are lenders ) . Being a creditor , bondholders have priority over
stockholders . This means they will be repaid in advance of stockholders , but will rank behind secured creditors , in the event of bankruptcy . Another
difference is that bonds usually have a defined term , or maturity , after which the bond is redeemed , whereas stocks typically remain outstanding indefinitely
. An exception is an irredeemable bond , such as a consol , which is a perpetuity , that is , a bond with no maturity .
</item 2>

<item 3>
Bond (finance)
Contents ( hide ) 1 Etymology 2 Issuance 3 Features 3.1 Principal 3.2 Maturity 3.3 Coupon 3.4 Yield 3.5 Credit quality 3.6 Market price 3.7 Others 4 Types 4.1
Foreign currencies 5 Bond valuation 6 Investing in bonds 6.1 Bond indices 7 See also 8 References 9 External links Etymology ( edit ) In English , the word ``
bond '' relates to the etymology of `` bind '' . In the sense `` instrument binding one to pay a sum to another '' , use of the word `` bond '' dates from at
least the 1590s . Issuance ( edit ) Bonds are issued by public authorities , credit institutions , companies and supranational institutions in the primary
markets . The most common process for issuing bonds is through underwriting . When a bond issue is underwritten , one or more securities firms or banks ,
forming a syndicate , buy the entire issue of bonds from the issuer and re-sell them to investors . The security firm takes the risk of being unable to sell on
the issue to end investors .
</item 3>

<item 4>
Bond (finance)
For other uses , see Bond ( disambiguation ) . Securities Securities ( show ) Banknote Bond Debenture Derivative Stock Markets ( show ) Stock market Commodity
market Foreign exchange market Futures exchange Over-the - counter market ( OTC ) Spot market Bonds by coupon ( show ) Fixed rate bond Floating rate note
Inflation - indexed bond Perpetual bond Zero - coupon bond Commercial paper Bonds by issuer ( show ) Corporate bond Government bond Municipal bond Pfandbrief
Equities ( stocks ) ( show ) Stock Share Initial public offering ( IPO ) Short selling Investment funds ( show ) Mutual fund Closed - end fund Exchange - traded
fund ( ETF ) Hedge fund Index fund Segregated fund Structured finance ( show ) Securitization Agency security Asset - backed security Mortgage - backed security
Commercial mortgage - backed security Residential mortgage - backed security Tranche Collateralized debt obligation Collateralized fund obligation
Collateralized mortgage obligation Credit - linked note Unsecured debt Derivatives ( show ) Forward Futures Option Swap Warrant Credit derivative Hybrid
security In finance , a bond is an instrument of indebtedness of the bond issuer to the holders . The most common types of bonds include municipal bonds and
corporate bonds .
</item 4>

<item 5>
Bond (finance)
An alternative process for bond issuance , which is commonly used for smaller issues and avoids this cost , is the private placement bond . Bonds sold directly
to buyers may not be tradeable in the bond market . Historically an alternative practice of issuance was for the borrowing government authority to issue bonds
over a period of time , usually at a fixed price , with volumes sold on a particular day dependent on market conditions . This was called a tap issue or bond
tap . Features ( edit ) Principal ( edit ) 1978 $1,000 U.S. Treasury Bond Nominal , principal , par , or face amount is the amount on which the issuer pays
interest , and which , most commonly , has to be repaid at the end of the term . Some structured bonds can have a redemption amount which is different from the
face amount and can be linked to performance of particular assets . Maturity ( edit ) The issuer has to repay the nominal amount on the maturity date . As long
as all due payments have been made , the issuer has no further obligations to the bond holders after the maturity date .
</item 5>

<item 6>
Bond (finance)
A company 's bondholders may lose much or all their money if the company goes bankrupt . Under the laws of many countries ( including the United States and
Canada ) , bondholders are in line to receive the proceeds of the sale of the assets of a liquidated company ahead of some other creditors . Bank lenders ,
deposit holders ( in the case of a deposit taking institution such as a bank ) and trade creditors may take precedence . There is no guarantee of how much money
will remain to repay bondholders . As an example , after an accounting scandal and a Chapter 11 bankruptcy at the giant telecommunications company Worldcom , in
2004 its bondholders ended up being paid 35.7 cents on the dollar . In a bankruptcy involving reorganization or recapitalization , as opposed to liquidation ,
bondholders may end up having the value of their bonds reduced , often through an exchange for a smaller number of newly issued bonds . Some bonds are callable
, meaning that even though the company has agreed to make payments plus interest towards the debt for a certain period of time , the company can choose to pay
off the bond early .
</item 6>

<item 7>
Bond (finance)
The latter are often issued in tranches . The senior tranches get paid back first , the subordinated tranches later . Covered bonds are backed by cash flows
from mortgages or public sector assets . Contrary to asset - backed securities the assets for such bonds remain on the issuers balance sheet . Perpetual bonds
are also often called perpetuities or ' Perps ' . They have no maturity date . The most famous of these are the UK Consols , which are also known as Treasury
Annuities or Undated Treasuries . Some of these were issued back in 1888 and still trade today , although the amounts are now insignificant . Some ultra-long -
term bonds ( sometimes a bond can last centuries : West Shore Railroad issued a bond which matures in 2361 ( i.e. 24th century ) are virtually perpetuities from
a financial point of view , with the current value of principal near zero . Bearer bond is an official certificate issued without a named holder . In other
words , the person who has the paper certificate can claim the value of the bond .
</item 7>

<item 8>
Bond (finance)
A European callable has only one call date . This is a special case of a Bermudan callable . An American callable can be called at any time until the maturity
date . A death put is an optional redemption feature on a debt instrument allowing the beneficiary of the estate of a deceased bondholder to put ( sell ) the
bond back to the issuer at face value in the event of the bondholder 's death or legal incapacitation . This is also known as a `` survivor 's option '' .
Sinking fund provision of the corporate bond indenture requires a certain portion of the issue to be retired periodically . The entire bond issue can be
liquidated by the maturity date ; if not , the remainder is called balloon maturity . Issuers may either pay to trustees , which in turn call randomly selected
bonds in the issue , or , alternatively , purchase bonds in open market , then return them to trustees . Bonds are often identified by its international
securities identification number , or ISIN , which is a 12 digit alphanumeric code that uniquely identifies debt securities .
</item 8>

<item 9>
Bond (finance)
The net proceeds that the issuer receives are thus the issue price , less issuance fees . The market price of the bond will vary over its life : it may trade at
a premium ( above par , usually because market interest rates have fallen since issue ) , or at a discount ( price below par , if market rates have risen or
there is a high probability of default on the bond ) . Others ( edit ) Indentures and Covenants -- An indenture is a formal debt agreement that establishes the
terms of a bond issue , while covenants are the clauses of such an agreement . Covenants specify the rights of bondholders and the duties of issuers , such as
actions that the issuer is obligated to perform or is prohibited from performing . In the U.S. , federal and state securities and commercial laws apply to the
enforcement of these agreements , which are construed by courts as contracts between issuers and bondholders . The terms may be changed only with great
difficulty while the bonds are outstanding , with amendments to the governing document generally requiring approval by a majority ( or super-majority ) vote of
the bondholders .
</item 9>

<item 10>
Bond (finance)
The security firm takes the risk of being unable to sell on the issue to end investors . Primary issuance is arranged by bookrunners who arrange the bond issue
, have direct contact with investors and act as advisers to the bond issuer in terms of timing and price of the bond issue . The bookrunner is listed first
among all underwriters participating in the issuance in the tombstone ads commonly used to announce bonds to the public . The bookrunners ' willingness to
underwrite must be discussed prior to any decision on the terms of the bond issue as there may be limited demand for the bonds . In contrast , government bonds
are usually issued in an auction . In some cases , both members of the public and banks may bid for bonds . In other cases , only market makers may bid for
bonds . The overall rate of return on the bond depends on both the terms of the bond and the price paid . The terms of the bond , such as the coupon , are fixed
in advance and the price is determined by the market . In the case of an underwritten bond , the underwriters will charge a fee for underwriting .
</item 10>

<item 11>
Bond (finance)
A variation are stepped - coupon bonds , whose coupon increases during the life of the bond . Floating rate notes ( FRNs , floaters ) have a variable coupon
that is linked to a reference rate of interest , such as Libor or Euribor . For example , the coupon may be defined as three - month USD LIBOR + 0.20 % . The
coupon rate is recalculated periodically , typically every one or three months . Zero - coupon bonds ( zeros ) pay no regular interest . They are issued at a
substantial discount to par value , so that the interest is effectively rolled up to maturity ( and usually taxed as such ) . The bondholder receives the full
principal amount on the redemption date . An example of zero coupon bonds is Series E savings bonds issued by the U.S. government . Zero - coupon bonds may be
created from fixed rate bonds by a financial institution separating ( `` stripping off '' ) the coupons from the principal . In other words , the separated
coupons and the final principal payment of the bond may be traded separately . See IO ( Interest Only ) and PO ( Principal Only ) .
</item 11>

<item 12>
Bond (finance)
The most common types of bonds include municipal bonds and corporate bonds . The bond is a debt security , under which the issuer owes the holders a debt and (
depending on the terms of the bond ) is obliged to pay them interest ( the coupon ) or to repay the principal at a later date , termed the maturity date .
Interest is usually payable at fixed intervals ( semiannual , annual , sometimes monthly ) . Very often the bond is negotiable , that is , the ownership of the
instrument can be transferred in the secondary market . This means that once the transfer agents at the bank medallion stamp the bond , it is highly liquid on
the secondary market . Thus a bond is a form of loan or IOU : the holder of the bond is the lender ( creditor ) , the issuer of the bond is the borrower (
debtor ) , and the coupon is the interest . Bonds provide the borrower with external funds to finance long - term investments , or , in the case of government
bonds , to finance current expenditure . Certificates of deposit ( CDs ) or short - term commercial paper are considered to be money market instruments and not
bonds : the main difference is the length of the term of the instrument .
</item 12>

<item 13>
Bond (finance)
The length of time until the maturity date is often referred to as the term or tenure or maturity of a bond . The maturity can be any length of time , although
debt securities with a term of less than one year are generally designated money market instruments rather than bonds . Most bonds have a term of up to 30 years
. Some bonds have been issued with terms of 50 years or more , and historically there have been some issues with no maturity date ( irredeemable ) . In the
market for United States Treasury securities , there are three categories of bond maturities : short term ( bills ) : maturities between one and five years ;
medium term ( notes ) : maturities between six and twelve years ; long term ( bonds ) : maturities longer than twelve years . Coupon ( edit ) The coupon is the
interest rate that the issuer pays to the holder . Usually this rate is fixed throughout the life of the bond . It can also vary with a money market index ,
such as LIBOR , or it can be even more exotic .
</item 13>

<item 14>
Bond (finance)
Optionality : Occasionally a bond may contain an embedded option ; that is , it grants option - like features to the holder or the issuer : Callability -- Some
bonds give the issuer the right to repay the bond before the maturity date on the call dates ; see call option . These bonds are referred to as callable bonds .
Most callable bonds allow the issuer to repay the bond at par . With some bonds , the issuer has to pay a premium , the so - called call premium . This is
mainly the case for high - yield bonds . These have very strict covenants , restricting the issuer in its operations . To be free from these covenants , the
issuer can repay the bonds early , but only at a high cost . Putability -- Some bonds give the holder the right to force the issuer to repay the bond before the
maturity date on the put dates ; see put option . These are referred to as retractable or putable bonds . Call dates and put dates -- the dates on which
callable and putable bonds can be redeemed early . There are four main categories : A Bermudan callable has several call dates , usually coinciding with coupon
dates .
</item 14>

<item 15>
Bond (finance)
average life Yield curve Yield spread Yield to maturity Z - spread Securitized products Asset - backed security Collateralized debt obligation Collateralized
mortgage obligation Commercial mortgage - backed security Mortgage - backed security Bond options Callable bond Convertible bond Embedded option Exchangeable
bond Extendible bond Puttable bond Institutions Commercial Mortgage Securities Association ( CMSA ) International Capital Market Association ( ICMA ) Securities
Industry and Financial Markets Association ( SIFMA ) Corporate finance and investment banking Capital structure Convertible debt Exchangeable debt Mezzanine
debt Pari passu Preferred equity Second lien debt Senior debt Senior secured debt Shareholder loan Stock Subordinated debt Warrant Transactions ( terms /
conditions ) Equity offerings At - the - market offering Book building Bookrunner Corporate spin - off Equity carve - out Follow - on offering Greenshoe Reverse
Initial public offering Private placement Public offering Rights issue Seasoned equity offering Secondary market offering Underwriting Mergers and acquisitions
Buy side Control premium Demerger Divestment Drag - along right Management due diligence Managerial entrenchment Minority discount Pitch book Pre-emption right
Proxy fight Post-merger integration Sell side Shareholder rights plan Special - purpose entity Special situation Squeeze out Staggered board of directors Stock
swap Super-majority amendment Tag - along right
</item 15>

<item 16>
Bond (finance)
government . Receipt for temporary bonds for the state of Kansas issued in 1922 Other indexed bonds , for example equity - linked notes and bonds indexed on a
business indicator ( income , added value ) or on a country 's GDP . Asset - backed securities are bonds whose interest and principal payments are backed by
underlying cash flows from other assets . Examples of asset - backed securities are mortgage - backed securities ( MBSs ) , collateralized mortgage obligations
( CMOs ) and collateralized debt obligations ( CDOs ) . Subordinated bonds are those that have a lower priority than other bonds of the issuer in case of
liquidation . In case of bankruptcy , there is a hierarchy of creditors . First the liquidator is paid , then government taxes , etc . The first bond holders in
line to be paid are those holding what is called senior bonds . After they have been paid , the subordinated bond holders are paid . As a result , the risk is
higher . Therefore , subordinated bonds usually have a lower credit rating than senior bonds . The main examples of subordinated bonds can be found in bonds
issued by banks , and asset - backed securities .
</item 16>

<item 17>
Bond (finance)
In other words , the person who has the paper certificate can claim the value of the bond . Often they are registered by a number to prevent counterfeiting ,
but may be traded like cash . Bearer bonds are very risky because they can be lost or stolen . Especially after federal income tax began in the United States ,
bearer bonds were seen as an opportunity to conceal income or assets . U.S. corporations stopped issuing bearer bonds in the 1960s , the U.S. Treasury stopped
in 1982 , and state and local tax - exempt bearer bonds were prohibited in 1983 . Registered bond is a bond whose ownership ( and any subsequent purchaser ) is
recorded by the issuer , or by a transfer agent . It is the alternative to a Bearer bond . Interest payments , and the principal upon maturity are sent to the
registered owner . A government bond , also called Treasury bond , is issued by a national government and is not exposed to default risk . It is characterized
as the safest bond , with the lowest interest rate . A treasury bond is backed by the `` full faith and credit '' of the relevant government .
</item 17>

<item 18>
Bond (finance)
That relationship is the definition of the redemption yield on the bond , which is likely to be close to the current market interest rate for other bonds with
similar characteristics . ( Otherwise there would be arbitrage opportunities . ) The yield and price of a bond are inversely related so that when market
interest rates rise , bond prices fall and vice versa . The market price of a bond may be quoted including the accrued interest since the last coupon date . (
Some bond markets include accrued interest in the trading price and others add it on separately when settlement is made . ) The price including accrued interest
is known as the `` full '' or `` dirty price '' . ( See also Accrual bond . ) The price excluding accrued interest is known as the `` flat '' or `` clean price
'' . The interest payment ( `` coupon payment '' ) divided by the current price of the bond is called the current yield ( this is the nominal yield multiplied
by the par value and divided by the price ) . There are other yield measures that exist such as the yield to first call , yield to worst , yield to first par
call , yield to put , cash flow yield and yield to maturity .
</item 18>

<item 19>
Bond (finance)
The name `` coupon '' arose because in the past , paper bond certificates were issued which had coupons attached to them , one for each interest payment . On
the due dates the bondholder would hand in the coupon to a bank in exchange for the interest payment . Interest can be paid at different frequencies : generally
semi-annual , i.e. every 6 months , or annual . Bond issued by the Dutch East India Company in 1623 Yield ( edit ) The yield is the rate of return received from
investing in the bond . It usually refers either to The current yield , or running yield , which is simply the annual interest payment divided by the current
market price of the bond ( often the clean price ) . The yield to maturity , or redemption yield , which is a more useful measure of the return of the bond .
This takes into account the current market price , and the amount and timing of all remaining coupon payments and of the repayment due on maturity . It is
equivalent to the internal rate of return of a bond . Credit quality ( edit ) The quality of the issue refers to the probability that the bondholders will
receive the amounts promised at the due dates .
</item 19>

<item 20>
Bond (finance)
Book - entry bond is a bond that does not have a paper certificate . As physically processing paper bonds and interest coupons became more expensive , issuers (
and banks that used to collect coupon interest for depositors ) have tried to discourage their use . Some book - entry bond issues do not offer the option of a
paper certificate , even to investors who prefer them . Lottery bonds are issued by European and other states . Interest is paid as on a traditional fixed rate
bond , but the issuer will redeem randomly selected individual bonds within the issue according to a schedule . Some of these redemptions will be for a higher
value than the face value of the bond . War bond is a bond issued by a government to fund military operations during wartime . This type of bond has low return
rate . Serial bond is a bond that matures in installments over a period of time . In effect , a $100,000 , 5 - year serial bond would mature in a $20,000
annuity over a 5 - year interval . Revenue bond is a special type of municipal bond distinguished by its guarantee of repayment solely from revenues generated
by a specified revenue - generating entity associated with the purpose of the bonds .
</item 20>
=== END ITEM id=c28e392bebdd8074 ===

=== ITEM id=46bb1053441ba9e3 ===
Gold sentences and facts:
Sentence 0: Pramod Bhasin stepped down as President and CEO of Genpact, India's largest business process outsourcing (BPO) company, becoming non-executive Vice Chairman in 2011.
  Fact 0.0: Pramod Bhasin stepped down as President of Genpact.
  Fact 0.1: Pramod Bhasin stepped down as CEO of Genpact.
  Fact 0.2: Genpact is India's largest business process outsourcing (BPO) company.
  Fact 0.3: Pramod Bhasin became non-executive Vice Chairman in 2011.
Sentence 1: Genpact is a global business process management and services and IT corporation with key offices in New York City, United States.
  Fact 1.0: Genpact is a global business process management and services corporation.
  Fact 1.1: Genpact is an IT corporation.
  Fact 1.2: Genpact has key offices in New York City, United States.

Retrieved items:
<item 1>
Summit Behavioral Healthcare
Summit Behavioral Healthcare (Summit BHC) is a Brentwood, Tennessee-based behavioral health services company that owns and operates a large network of addiction
treatment centers throughout the United States.

 Originating in 2012, the company was founded by Trey Carter, former CEO of Acadia Healthcare.

 In March 2015, Chicago, IL based investment firm Flexpoint Ford provided Round 1 funding to launch Summit BHC's growth plan.
</item 1>

<item 2>
Mike Long (American businessman)
Mike Long is an American business man, former CEO of several public companies, and currently a founding partner of Sulgrave Partners LLC.

 He served as the President and Chief Executive Officer of Continuum, an Austin, Texas IT consulting company, from 1991 to 1997, having started with Continuum
as a Director in 1983.

 In 1997, Long was named CEO of Healtheon Corporation (now WebMD), succeeding former CEO David Schnell.

 Long oversaw Healtheon's initial public offering, traveling between Europe and the United States to woo investors.

 Long was able to secure the required investment funds, and saw Healtheon's stock price rise from $8 to a high of $120.

 In 2002, Long was recruited to fix the financial struggles of Move, Inc., a company plagued by more than $4 billion in lawsuits and hemorrhaging tens of
millions of dollars a quarter.

 As Chief Executive Officer, Long was able to revive Homestore, Inc., by changing the business model, rebranding the company as Move, Inc. and returning it to
profitability.
</item 2>

<item 3>
Robin Chase
Robin Chase is a transportation entrepreneur.

 She is co-founder and former CEO of Zipcar.

 She is also the founder and former CEO of Buzzcar, a peer-to-peer car sharing service, acquired by Drivy.

 She also started the defunct GoLoco.org, a ride-sharing company.

 She is co-founder and Executive Chairman of Veniam, a vehicle network communications company.

 She authored the book, Peers Inc: How People and Platforms are Inventing the Collaborative Economy and Reinventing Capitalism.
</item 3>

<item 4>
Prem Ganapathy
Prem Ganapathy is an Indian entrepreneur and businessman.

 He is the founder of the restaurant chain Dosa plaza.

 Starting with meager investment, he expanded Dosa plaza into a restaurant chain with 45 outlets in India, New Zealand, Oman, and UAE.
</item 4>

<item 5>
Blue Origin
Blue Origin is an American privately funded aerospace manufacturer and spaceflight services company set up by Amazon.com founder Jeff Bezos with its
headquarters in Kent, Washington.

 The company is developing technologies to enable private human access to space with the goal to dramatically lower costs and increase reliability.

 Blue Origin is employing an incremental approach from suborbital to orbital flight, with each developmental step building on its prior work.

 The company motto is ""Gradatim Ferociter"", Latin for "Step by Step, Ferociously".

 Blue Origin is developing a variety of technologies, with a focus on rocket-powered Vertical Takeoff and Vertical Landing (VTVL) vehicles for access to
suborbital and orbital space.

 The company's name refers to the blue planet, Earth, as the point of origin.
</item 5>

<item 6>
Simtek
Simtek (Simulation Technology) was an engineering consultancy firm and Formula One racing team.

 The Formula One (F1) engineering consultancy arm, Simtek Research, was founded in 1989 by Max Mosley and Nick Wirth.

 It originally was involved in many areas of Formula One, including wind tunnel construction and chassis building for third parties.

 Simtek Grand Prix, the racing team, launched in 1993 and competed in the 1994 and 1995 seasons achieving a best result of ninth place.

 With large debts and a lack of sponsorship money, Simtek went into voluntary liquidation in June 1995.
</item 6>

<item 7>
Pharma Medica
Pharma Medica Research Inc. is an American research and development company that works with pharmaceutical companies and performs clinical trials in the
pharmaceutical and biotechnology industry.

 The company is based in Toronto, Canada with headquarters in Mississauga, Ontario.

 Pharma Medica has locations in Scarborough, Ontario and St. Charles, Missouri.
</item 7>

<item 8>
Pramod Bhasin
Pramod Bhasin stepped down as President and CEO of Genpact, India's largest business process outsourcing (BPO) company, becoming non-executive Vice Chairman in
2011.
</item 8>

<item 9>
Optimus S.A.
Optimus S.A. was a Polish company specializing in assembly of PCs, fiscal systems, and providing complex IT solutions for companies.In the 1990s Optimus was one
of the leaders of the Polish computer market.
</item 9>

<item 10>
Richard Yoo
Richard Yoo is an American entrepreneur, the co-founder and former CEO of the web hosting company Rackspace, and the founder and former CEO of web hosting
company ServerBeach.
</item 10>

<item 11>
Bombardier Inc.
Bombardier Inc. (] ) is a multinational aerospace and transportation company based in Montreal, Quebec, Canada.

 Starting as a maker of snow machines or snowmobiles, over the years it has grown into a large manufacturer of regional airliners, business jets, mass
transportation equipment, and recreational equipment, and a provider of financial services.
</item 11>

<item 12>
Luxify
Luxify is a Hong Kong-based company, providing an online marketplace for new, vintage and pre-owned luxury goods.

 The company manages an online marketplace website in which members buy and sell a variety of luxury goods.

 It was Hong Kong's first online marketplace to buy and sell luxury goods The site has over 15 categories, including real estate, watches, jewelry, luxury cars,
yachts, aircraft, luxury handbags, art, collectibles, furniture, antiques and fine wines & spirits.

 As of March 2016, the website had over 22,000 listings from luxury dealers from all over the world, making a US$18.6 billion marketplace.

 Luxify also has offices in Singapore and London and local partners in Shanghai and Jakarta.
</item 12>

<item 13>
Dun &amp; Bradstreet
Dun & Bradstreet, Inc. () is a company that provides commercial data, analytics and insights for business, headquartered in Short Hills, a community in
Millburn, New Jersey, US.

 It offers a wide range of products, and services for risk and finance, operations and supply, and sales and marketing professionals, as well as research and
insights on global business issues, serving customers in government and industries such as communications, technology, strategic financial services, and
retail/telecommunications/manufacturing markets.

 Often referred to as D&B, the company’s database contains more than 265 million business records worldwide.
</item 13>

<item 14>
Alex Algard
Alex Algard is an Internet entrepreneur.

 He is the founder and former CEO of CarDomain, the founder and former CEO of Whitepages.com, and the founder and current CEO of Hiya.
</item 14>

<item 15>
Genpact
Genpact is a global business process management and services and IT corporation with key offices in New York City, United States.

 It’s listed on the New York Stock Exchange under the symbol G.In 2016, the company reported net revenues of US$2.57 billion with more than 77,000 employees in
20 countries.

 Genpact provides consulting services to hundreds of clients, including approximately one-fifth of the Fortune Global 500.
</item 15>

<item 16>
Swarth Group
Swarth Group is a private equity company, owned by Israeli investor Shaul Shani.

 In 2007, it purchased Israeli ECI Telecom for $ 1.24 billion.

 The company headquarters are in Petah Tikva, Israel.

 The company specialises in Telecoms.

 In 2008, it acquired a 16.44% share of GVT Holding, which owns GVT Holland, and itself owns 22.9% of Brazilian telecom firm Global Village Telecom.

 The stake was purchased from Nochi Dankner's Discount Investment Corporation Ltd..

 In 2009 Swarth group sold its holding in GVT to Vivendi the deal reflects a 15.8% premium on the price paid for it by Swarth in 2008.
</item 16>

<item 17>
Triple Canopy
Triple Canopy, Inc., is a private security company that provides integrated security, mission support and risk management services to corporate, government and
non-profit clients.

 The firm was founded in May 2003 by veteran U.S. Army Special Forces Soldiers, including former Delta Operators.

 In June 2014 the firm merged with rival security contracting firm, Academi, formerly Blackwater, thus forming the new company Constellis Group.

 The new CEO of Constellis Group is the former CEO of Academi, Craig Nixon, and training facilities are to be consolidated at the existing Academi training
facility in North Carolina.

 It was staffed by, among others, a number of former Army Special Operations personnel, Special Forces Soldiers, Rangers, SEALs, MARSOC Critical Skills
Operators, other special operations personnel, and a select few law enforcement officers.

 Over 5,000 employees worked for Triple Canopy at the time of the merger.
</item 17>

<item 18>
Mike Long (American businessman)
and returning it to profitability.

 Touching on his experience of bringing about the initial public offerings of web-based businesses, Long would say that investors needed to be presented "with
an entirely new face every few months," and that "the only way to run one of these Silicon Valley companies was to forget everything you'd learned outside of
Silicon Valley."
</item 18>

<item 19>
Joseph Saunders
Joseph W. Saunders (born c. 1945) is the executive chairman and former CEO of the multibillion-dollar global payments technology company Visa Inc., appointed in
2007.

 Before joining Visa International, he was assigned as president of card services for Washington Mutual, Inc. since acquiring Providian Financial Corporation in
October 2005.

 Saunders was president and CEO of Providian from November 2001, and chairman of the board from May 2002, until Washington Mutual’s Purchasing of Providian in
2005.

 From 1997 until 2001, Saunders served as chairman and CEO of Fleet Credit Card Services.
</item 19>

<item 20>
Bumble and bumble
Bumble and bumble Products, LLC is one of 27 brands owned by Estée Lauder Companies, Inc.

 It was founded as a New York City hair salon in 1977 by hairdresser and entrepreneur Michael Gordon.

 The company operates two flagship salons in Manhattan: a midtown location on East 56th Street and on the top two floors of The House of Bumble in the
Meatpacking District.
</item 20>
=== END ITEM id=46bb1053441ba9e3 ===
