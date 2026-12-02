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

=== ITEM id=160765746dcb84e4 ===
Gold sentences and facts:
Sentence 0: It was confirmed on 25 January 2018 , that Dancing on Ice had been recommissioned for an eleventh series to air in 2019 .
  Fact 0.0: On 25 January 2018, it was confirmed that Dancing on Ice had been recommissioned.
  Fact 0.1: Dancing on Ice was recommissioned for an eleventh series.
  Fact 0.2: The eleventh series is to air in 2019.

Retrieved items:
<item 1>
Dancing on Ice
Nina Ulanova Eliminated 10th Sam Attwater Series 6 -- 1st Vicky Ogden Eliminated 11th Beth Tweddle Series 8 -- 1st Łukasz Różycki Third place Hayley Tamaddon
Series 5 -- 1st Daniel Whiston Runner up Ray Quinn Series 4 -- 1st Maria Filippov Winner Series 10 ( 2018 ) Main article : Dancing on Ice ( series 10 ) On 4
September 2017 , it was announced on This Morning that Dancing on Ice would return with Willoughby and Schofield as presenters , and Torvill and Dean returning
in new roles of head judges . It was also revealed that Jason Gardiner would be returning to the Ice Panel , along with Diversity member Ashley Banjo . With the
announcement of the new series it was confirmed that the show would have a new set , new graphics , a new logo and a new theme tune , including the contestants
and professionals faces for the first time . The show 's new logo was released on the official Twitter account . The series will be filmed at RAF Bovingdon .
</item 1>

<item 2>
Dancing on Ice
His replacement was The X Factor contestant Chico Slimani . Celebrity Known for Professional partner Status Andy Akinwolere TV presenter Maria Filippov
Eliminated 1st Laila Morse Actress Łukasz Różycki Eliminated 2nd Mark Rhodes TV presenter Frankie Poultney Eliminated 3rd Corey Feldman Actor Brooke Castile
Eliminated 4th Charlene Tilton Actress Matthew Gonzalez Eliminated 5th Rosemary Conley Businesswoman & author Mark Hanretty Eliminated 6th Sébastien Foucan
Freerunner Brianne Delcourt Eliminated 7th Heidi Range Singer ( Sugababes ) Andrei Lipanov Eliminated 8th Sam Nixon TV presenter Alexandra Schauman Eliminated
9th Andy Whyment Actor Vicky Ogden Eliminated 10th Chemmy Alcott Alpine ski racer Sean Rice Eliminated 11th Jennifer Ellison Actress Daniel Whiston Eliminated
12th Chico Slimani Singer Jodeyne Higgins Third place Jorgie Porter Actress Matt Evers Second place Matthew Wolfenden Actor Nina Ulanova Winner Series 8 ( 2013
) Main article : Dancing on Ice ( series 8 ) The eighth series started on 6 January 2013 .
</item 2>

<item 3>
Dancing on Ice
AudienceTickets.net . Retrieved 24 December 2012 . Jump up ^ ( 1 ) Archived 26 January 2013 at Archive.is ^ Jump up to : Eames , Tom ( 21 May 2013 ) . `` '
Dancing on Ice ' to air final series in 2014 , confirms Torvill and Dean '' . Digital Spy . Retrieved 21 May 2013 . ^ Jump up to : `` ' Dancing on Ice ' to
survive axe ? '' . Digital Spy. 24 June 2013 . ^ Jump up to : `` Dancing on Ice to end in 2014 '' . ITV Press Centre . 22 October 2013 . Jump up ^ `` Dancing on
Ice to return in 2018 '' . ITV Press Centre . 4 September 2017 . Jump up ^ `` Dancing on Ice confirms Ashley Banjo as judge for 2018 series '' . Digital Spy .
Retrieved 19 October 2017 . Jump up ^ `` Is Jason Gardiner returning to Dancing on Ice ? Judging line - up of ITV show CONFIRMED '' . Radio Times .
</item 3>

<item 4>
Dancing on Ice
Christopher Dean and Jayne Torvill returned to mentor the contestants , with Karen Barber moving from The Ice Panel to the role of head coach . Phillip
Schofield and Holly Willoughby returned as co-presenters for their sixth series . Jason Gardiner , Robin Cousins and Emma Bunton returned to The Ice Panel , but
Nicky Slater did not . The contestants for the sixth series are : Celebrity Known for Professional partner Status Angela Rippon TV presenter Sean Rice Did not
qualify ( Qualifying round 1 ) Nadia Sawalha Actress & TV presenter Mark Hanretty Craig McLachlan Actor Maria Filippov Did not qualify ( Qualifying round 2 )
Elen Rivas Model Łukasz Różycki Steven Arnold Actor Nina Ulanova Eliminated 1st Dominic Cork Cricketer Alexandra Schauman Eliminated 2nd Jennifer Metcalfe
Actress Sylvain Longchambon Eliminated 3rd Comedy Dave Radio DJ Frankie Poultney Eliminated 4th Kerry Katona Singer ( Atomic Kitten ) Daniel Whiston Eliminated
5th Vanilla Ice Rapper Katie Stainsby Eliminated 6th Denise Welch Actress & TV presenter Matt Evers Eliminated 7th Jeff Brazier TV
</item 4>

<item 5>
Dancing on Ice
the show was renamed following the failure of ITV 's celebrity oriented 2005 summer schedule . Dancing on Ice is frequently compared to the BBC 's Strictly Come
Dancing . In 2004 , the BBC aired a Strictly special entitled Strictly Ice Dancing at Christmas , which was won by England goalkeeper David Seaman ( who was a
contestant in series 1 of Dancing on Ice ) . ITV 's show was given a January premiere amidst network doubts about its viability but became a surprise hit in
Britain , where it became the third highest rated television show of 2006 . It attained an impressive 13 million viewers for the final in March . Britain 's
best - known ice - skating duo and former Olympic champions Jayne Torvill and Christopher Dean help to train the aspiring dancers , and also appear throughout
the show with comments and advice . Head Coach Karen Barber also trains the skaters for the live show . From the beginning , Torvill and Dean opened every
episode with a performance , with the exception of the second , third and fourth shows of the fourth series , when Torvill performed alone due to Dean 's
recovery from a shoulder operation .
</item 5>

<item 6>
Dancing on Ice
23 27 March 2011 9.35 2011 8.15 7 23 8 January 2012 8.42 25 March 2012 7.01 2012 6.63 8 19 6 January 2013 7.49 10 March 2013 7.36 2013 6.32 9 19 5 January 2014
6.76 9 March 2014 5.98 2014 5.04 10 10 7 January 2018 8.56 11 March 2018 2018 Awards Year Group Award Result Reference ( s ) 2006 National Television Awards
Most Popular Entertainment Programme Nominated 2007 National Television Awards Most Popular Talent Show Nominated 2008 National Television Awards Most Popular
Talent Show Nominated TV Quick Awards Best Talent Show Nominated 2009 National Television Awards Most Popular Talent Show Nominated TV Quick Awards Best Talent
Show Nominated RTS Craft & Design Award Best Costume Design Won RTS Craft & Design Award Best Multicamera Work Nominated RTS Craft & Design Award Best Costume
Design Nominated 2011 National Television Awards Most Popular Talent Show Nominated RTS
</item 6>

<item 7>
Dancing on Ice
The contestants for the first series were : Celebrity Known for Professional partner Status Tamara Beckwith Socialite Sergey Malyshev Eliminated 1st Andi Peters
TV presenter Tamara Sharp Eliminated 2nd Andrea McLean TV presenter Doug Webster Eliminated 3rd John Barrowman Actor & singer Olga Sharutenko Eliminated 4th
Sean Wilson Actor Marika Humphreys Eliminated 5th Kelly Holmes Olympic middle distance runner Todd Sand Eliminated 6th David Seaman Retired footballer Pam
O'Connor Eliminated 7th Bonnie Langford Actress Matt Evers Third place Stefan Booth Actor & singer Kristina Lenko Runner - up Gaynor Faye Actress Daniel Whiston
Winner Series 2 ( 2007 ) Main article : Dancing on Ice ( series 2 ) The second series began on Saturday 20 January 2007 . In it , 11 celebrities competed ,
compared to ten in the first series . The final was held on Saturday 17 March 2007 . Phillip Schofield and Holly Willoughby returned to co-present , while Nicky
Slater , Jason Gardiner , Karen Barber and Robin Cousins returned to The Ice Panel .
</item 7>

<item 8>
Dancing on Ice
Dancing on Ice - wikipedia Dancing on Ice Jump to : navigation , search This article is about the British series . For elsewhere , see Dancing on Ice around the
world . For the most recent series , see Dancing on Ice ( series 10 ) . Dancing on Ice Title -- card used for the 2018 revival Created by ITV Studios Creative
director ( s ) Christopher Dean ( 2006 -- 2014 ) Jayne Torvill ( 2006 -- 2014 ) Presented by Phillip Schofield Holly Willoughby Christine Bleakley Jordan Banjo
( backstage ) Judges Robin Cousins Karen Barber Jason Gardiner Karen Kresge Nicky Slater Natalia Bestemianova Ruthie Henshall Emma Bunton Louie Spence Katarina
Witt Ashley Roberts Christopher Dean Jayne Torvill Ashley Banjo Voices of Tony Gubba ( 2006 -- 13 ) Simon Reed ( 2013 -- 14 ) Matt Chapman ( 2018 ) Sam
Matterface ( 2018 -- ) Theme music composer Paul Farrer Country of origin United Kingdom Original language ( s ) English No. of series 10 No.
</item 8>

<item 9>
Dancing on Ice
Daniel Whiston Robin Cousins Karen Barber Nicky Slater Jason Gardiner Emma Bunton Michael Ball ( week 6 ) Angela Rippon ( week 7 ) 6 9 January 2011 27 March
2011 16 Sam Attwater Brianne Delcourt Robin Cousins Jason Gardiner Emma Bunton N / A 7 8 January 2012 25 March 2012 15 Matthew Wolfenden Nina Ulanova Phillip
Schofield Christine Bleakley Robin Cousins Louie Spence Katarina Witt 8 6 January 2013 10 March 2013 12 10 Beth Tweddle Daniel Whiston Robin Cousins Karen
Barber Jason Gardiner Ashley Roberts 9 5 January 2014 9 March 2014 14 Ray Quinn Maria Filippov Nicky Slater ( weeks 6 & 7 ) 10 7 January 2018 11 March 2018 12
Jake Quickenden Vanessa Bauer Phillip Schofield Holly Willoughby Jordan Banjo ( Backstage ) Christopher Dean Jayne Torvill Jason Gardiner Ashley Banjo N / A
Presenters , judges and coaches Presenters gallery Phillip Schofield ( 2006 -- 2014 ,
</item 9>

<item 10>
Dancing on Ice
Dancing on Ice at itv.com Dancing on Ice at stv.tv Dancing on Ice on Facebook Dancing on Ice on Twitter Dancing on Ice on IMDb Dancing on Ice Series 5 6 7 8 9
10 Winners Celebrities Gaynor Faye Kyran Bracken Suzanne Shaw Ray Quinn Hayley Tamaddon Sam Attwater Matthew Wolfenden Beth Tweddle Jake Quickenden
Professionals Daniel Whiston Melanie Lambert Matt Evers Maria Filippov Brianne Delcourt Nina Ulanova Vanessa Bauer Other Professionals Viktoria Borzenkova
Brooke Castile Hamish Gaman Isabelle Gauthier Mark Hanretty Jodeyne Higgins Florentine Houdinière Marika Humphreys Sylvain Longchambon Pamela O'Connor Colin
Ratushniak Sean Rice Łukasz Różycki Todd Sand Olga Sharutenko Michael Zenezini Dancing on Ice around the world Versions United Kingdom United States Poland
Greece Australia Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>

<item 11>
Dancing on Ice
As part of ITV 's new revamped schedule at the start of 2008 , from the third series , the show aired on a Sunday night and featured updated music and new
titles as well as redesigned graphics . The series 3 finale was a massive draw , pulling an average 11.7 million viewers ( up from 9.6 million the previous year
) peaking at 12.6 million viewers over the two - hour slot , up over a million from series 2 . The seventh series began on 8 January 2012 , with Torvill and
Dean as coaches for which they will be paid £ 250,000 each series . Christine Bleakley was announced as the new co-presenter of the show replacing Holly
Willoughby , whilst Katarina Witt and Louie Spence replaced Emma Bunton and Jason Gardiner on the judging panel . On 20 November 2012 , it was announced that
Gardiner was to return to the panel for the 2013 series , replacing Spence .
</item 11>

<item 12>
Dancing on Ice
These required elements included : Assisted and unassisted jumps Use of a prop Forming a spiral position Flying above the ice , suspended by a harness A one
footed spin Shadow steps Classic moves of Torvill and Dean , sometimes with a choice between them Cross rolls Toe step sequences Pair spin One unique move Solo
skate Change of edge As of Series 9 , the required skating elements format has been removed . Main series results Series 1 ( 2006 ) Main article : Dancing on
Ice ( series 1 ) The first series began on Saturday 14 January 2006 and ended on Saturday 4 March 2006 , including ten celebrity skaters . The co-presenters
were Phillip Schofield and Holly Willoughby , while The Ice Panel consisted of one - time World Junior Figure Skating champion Nicky Slater , choreographer
Karen Kresge , theatre producer Jason Gardiner , two - time NHK Trophy champion Karen Barber and 1980 Olympic champion Robin Cousins .
</item 12>

<item 13>
Dancing on Ice
The contestants for the fourth series were : Celebrity Known for Professional partner Status Graeme Le Saux Former footballer Kristina Lenko Eliminated 1st (
Men 's round ) Gemma Bissix Actress Andrei Lipanov Eliminated 2nd ( Women 's round ) Jeremy Edwards Actor Darya Nucci Eliminated 3rd Michael Underwood TV
presenter Melanie Lambert Eliminated 4th Todd Carty Actor Susie Lipanova Eliminated 5th Ellery Hanley Rugby player Frankie Poultney Eliminated 6th Melinda
Messenger Model & TV presenter Fred Palascak Eliminated 7th Roxanne Pallett Actress Daniel Whiston Eliminated 8th Zöe Salmon TV presenter Matt Evers Eliminated
9th Coleen Nolan Singer & TV presenter Stuart Widdall Eliminated 10th Jessica Taylor Singer ( Liberty X ) Pavel Aubrecht Third place Donal MacIntyre Journalist
Florentine Houdinière Runner - up Ray Quinn Singer & actor Maria Filippov Winner Series 5 ( 2010 ) Main article : Dancing on Ice ( series 5 ) The fifth series
began on 10 January 2010 and ended on 28 March 2010 .
</item 13>

<item 14>
Dancing on Ice
N / A Todd Sand Kelly Holmes N / A Alexandra Schauman N / A Dr. Hilary Jones Dominic Cork Sam Nixon N / A Todd Carty N / A Tamara Sharp Andi Peters N / A Olga
Sharutenko John Barrowman N / A Keith Chegwin N / A Matej Silecky N / A Brooke Vincent Jenna Smith N / A Luke Campbell N / A Katie Stainsby N / A Vanilla Ice N
/ A Gary Lucy N / A Nina Ulanova N / A Steven Arnold Matthew Wolfenden N / A Kyran Bracken N / A Doug Webster Andrea McLean N / A Daniel Whiston Gaynor Faye
Emily Symons Linda Lusardi Roxanne Pallett Hayley Tamaddon Kerry Katona Jennifer Ellison Beth Tweddle Hayley Tamaddon Cheryl Baker Stuart Widdall N / A Coleen
Nolan Tana Ramsay N / A Michael Zenezini N / A Chloe Madeley N / A Lauren Goodger N / A Required elements From Series 1 to 8 , there was an element that the
skaters were required to perform as part of their routines .
</item 14>

<item 15>
Dancing on Ice
The series will be filmed at RAF Bovingdon . Celebrity Known for Professional partner Status Candice Brown The Great British Bake Off winner Matt Evers
Eliminated 1st Stephanie Waring Actress Sylvain Longchambon Eliminated 2nd Perri Shakes - Drayton Athlete Hamish Gaman Eliminated 3rd Cheryl Baker Singer (
Bucks Fizz ) & TV presenter Daniel Whiston Eliminated 4th Lemar Singer , songwriter & producer Melody Le Moal Eliminated 5th Antony Cotton Actor Brandee Malto
Eliminated 6th & 7th Donna Air Actress & TV presenter Mark Hanretty Alex Beresford Weather forecaster Brianne Delcourt Eliminated 8th Kem Cetinay Reality TV
star Alex Murphy Eliminated 9th Max Evans Rugby union player Ale Izquierdo Third place Brooke Vincent Actress Matej Silecky Runner - up Jake Quickenden Singer &
reality TV star Vanessa Bauer Winner Series 11 ( 2019 ) It was announced on 25 January 2018 that Dancing on Ice would return for an eleventh series in 2019 .
The presenters , judges and participating celebrities are yet to be confirmed by ITV .
</item 15>

<item 16>
Dancing on Ice
Denise Welch Actress & TV presenter Matt Evers Eliminated 7th Jeff Brazier TV presenter Isabelle Gauthier Eliminated 8th Johnson Beharry Soldier Jodeyne Higgins
Eliminated 9th Chloe Madeley Model & TV presenter Michael Zenezini Third place Laura Hamilton TV presenter Colin Ratushniak Second place Sam Attwater Actor
Brianne Delcourt Winner Series 7 ( 2012 ) Main article : Dancing on Ice ( series 7 ) The seventh series started on 8 January 2012 . The celebrities were
revealed on 3 January 2012 . Phillip Schofield returned as presenter and was joined by Christine Bleakley following the departure of Holly Willoughby , with
Christopher Dean , Jayne Torvill and Karen Barber returning to mentor the celebrities . Robin Cousins was the only judge from series 6 to return , with six
consecutive European champion Katarina Witt and choreographer Louie Spence replacing Emma Bunton and Jason Gardiner . The contestants for the seventh series are
as follows . Singer Chesney Hawkes was originally part of the line - up , but withdrew after sustaining an injury . His replacement was The X Factor contestant
Chico Slimani .
</item 16>

<item 17>
Dancing on Ice
The contestants for the third series were : Celebrity Known for Professional partner Status Sarah Greene TV presenter Fred Palascak Eliminated 1st Natalie
Pinkham TV presenter Andrei Lipanov Eliminated 2nd Michael Underwood TV presenter Melanie Lambert Withdrew Samantha Mumba Singer Pavel Aubrecht Eliminated 3rd
Aggie MacKenzie TV presenter Sergey Malyshev Eliminated 4th Tim Vincent TV presenter Victoria Borzenkova Eliminated 5th Steve Backley Olympic javelin thrower
Susie Lipanova Eliminated 6th Linda Lusardi Model & actress Daniel Whiston Eliminated 7th Greg Rusedski Tennis player Kristina Lenko Eliminated 8th Gareth Gates
Singer Maria Filippov Eliminated 9th Zaraah Abrahams Actress Fred Palascak Third place Chris Fountain Actor Frankie Poultney Runner - up Suzanne Shaw Singer (
Hear'Say ) Matt Evers Winner Series 4 ( 2009 ) Main article : Dancing on Ice ( series 4 ) The fourth series started on 11 January 2009 and ended on 22 March
2009 .
</item 17>

<item 18>
Dancing on Ice
A Danniella Westbrook N / A Charlene Tilton N / A Mark Hanretty N / A Nadia Sawalha Rosemary Conley Oona King Injured Donna Air Jodeyne Higgins N / A Johnson
Beharry Chico N / A Florentine Houdinière N / A Donal MacIntyre N / A Marika Humphreys Sean Wilson N / A Ale Izquierdo N / A Max Evans Robin Johnstone N / A
Gareth Thomas Joe Pasquale N / A Melanie Lambert N / A Kyran Bracken Michael Underwood Michael Underwood Mikey Graham N / A Melody Le Moal N / A Lemar Kristina
Lenko Stefan Booth Stephen Gately Greg Rusedski Graeme Le Saux N / A Andrei Lipanov N / A Clare Buckfield Natalie Pinkham Gemma Bissix Sinitta N / A Heidi Range
N / A Bonnie Langford N / A Susie Lipanova N / A Steve Backley Todd Carty Jeremy Sheffield N / A Sylvain Longchambon N / A Jennifer Metcalfe Injured Samia
Ghadie Jorgie Porter Stephanie Waring Brandee Malto N / A Antony Cotton Sergey Malyshev
</item 18>

<item 19>
Dancing on Ice
In 2012 they performed less regularly . Schofield previously presented with Holly Willoughby , with commentary originally from Tony Gubba ( later Simon Reed )
and voiceovers done by John Sachs . The members of The Ice Panel were originally Karen Barber , Jason Gardiner , Nicky Slater and Robin Cousins , and the fifth
judge varied from series to series : Karen Kresge in the first series , Natalia Bestemianova in the second , Ruthie Henshall in the third and fourth and Emma
Bunton in the fifth . In series 6 , there were only three judges : Gardiner , Cousins and Bunton . During the shows first two series , it ran two supplementary
programmes -- Dancing on Ice Defrosted , presented by Stephen Mulhern , and Dancing on Ice Exclusive ( or Dancing on Ice Extra during series 1 ) presented by
Andi Peters alongside Andrea McLean in series 1 and Ben Shephard in series 2 . In mid-2007 , it was announced that both shows would not return to accompany the
third series as the audience attracted was out of ITV2 's target range .
</item 19>

<item 20>
Dancing on Ice
Celebrity Known for Professional partner Status Pamela Anderson Actress Matt Evers Eliminated 1st Lauren Goodger Reality TV star Michael Zenezini Eliminated 2nd
Oona King Politician Mark Hanretty Eliminated 3rd Anthea Turner TV presenter Andrew Buchanan Eliminated 4th Shayne Ward Singer Maria Filippov Eliminated 5th Joe
Pasquale Comedian Vicky Ogden Eliminated 6th Keith Chegwin TV presenter Olga Sharutenko Eliminated 7th Samia Ghadie Actress Sylvain Longchambon Eliminated 8th
Gareth Thomas Retired rugby player Robin Johnstone Withdrew Luke Campbell Boxer Jenna Smith Third place Matt Lapinskas Actor Brianne Delcourt Second place Beth
Tweddle Olympic gymnast Daniel Whiston Winner Series 9 : all -- Stars ( 2014 ) Main article : Dancing on Ice ( series 9 ) The ninth series of Dancing on Ice
began airing on 5 January 2014 .
</item 20>
=== END ITEM id=160765746dcb84e4 ===

=== ITEM id=ac9232d3344d0579 ===
Gold sentences and facts:
Sentence 0: Fastbacks were a Seattle, Washington, punk rock band.
  Fact 0.0: Fastbacks were a punk rock band.
  Fact 0.1: Fastbacks were from Seattle, Washington.
Sentence 1: Local Natives (previously known as Cavil at Rest) is an American indie rock band based in Silver Lake, Los Angeles, California, United States.
  Fact 1.0: Local Natives is an American indie rock band.
  Fact 1.1: Local Natives was previously known as Cavil at Rest.
  Fact 1.2: Local Natives is based in Silver Lake, Los Angeles, California, United States.

Retrieved items:
<item 1>
Fader Label
FADER Label is an independent record label based in New York City that has released albums by Matt and Kim, Yuna, Editors, Neon Indian, Birdmonster, and Saul
Williams.

 It was founded in 2002 by Rob Stone and Jon Cohen.
</item 1>

<item 2>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 2>

<item 3>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 3>

<item 4>
Hummingbird (Local Natives album)
Hummingbird is the second studio album by American indie rock band Local Natives, released on January 29, 2013 on Frenchkiss Records in the US, and on
Infectious Records in Europe.

 Produced by The National guitarist Aaron Dessner, the album was preceded by the singles, "Breakers" and "Heavy Feet."

 "Breakers" reached #12 on the Billboard Top 200.

 The song "Mt. Washington" was also featured in the 2015 video game "Life Is Strange".
</item 4>

<item 5>
New Found Glory, formed in Florida in 1997, released the self-produced, cassette-only *A Very New Found Glory Christmas* in 2012: two originals, three covers,
2,000 copies, with *Home Alone*-parody artwork. Founding guitarist Steve Klein left in 2013. Their releases include 1999 debut *Nothing Gold Can Stay*,
soundtrack-cover EP *From the Screen to Your Stereo* (2000), and *Radiosurgery* (201
</item 5>

<item 6>
I Was Totally Destroying It
I Was Totally Destroying It is a five-piece powerpop band from Chapel Hill, North Carolina, featuring current and former members of Saddle Creek band Sorry
About Dresden.

 After self-releasing and touring the country behind their first full-length album, the band signed with Portland-based indie label Greyday Records.

 Since forming in 2007, the band has toured much of the country, playing with artists such as Conor Oberst and the Mystic Valley Band, Motion City Soundtrack,
Cursive, Superchunk, Portastatic, Ryan Ferguson (formerly of No Knife), Dear and the Headlights, Margot & the Nuclear So and So's, Snowden, Billy Bragg,
Annuals, Joan Jett, The Actual, Ozma, Polvo, Birds of Avalon and Blankface.

 Their next full-length, Horror Vacui, was released by Greyday in October 2009, and was co-produced by Josh Cain of Motion City Soundtrack.
</item 6>

<item 7>
Nothing Gold Can Stay (album)
Nothing Gold Can Stay is the debut studio album by American rock band New Found Glory, released on October 19, 1999 through independent record label Eulogy
Recordings.

 At the time, the band was then named "A New Found Glory", but later dropped the indefinite article "A" due to some fans struggling to find their records in
stores.

 The original pressings of the album contained samplings from several films including "The Outsiders" (1983), "Weird Science" (1985), and "That Thing You Do!

" (1996), as well as Robert Frost's poem "Nothing Gold Can Stay", after which the album is named.
</item 7>

<item 8>
Native Tour
The Native Tour (also known as the Native Summer Tour in North America or Native Fall Tour in Europe) is the third headlining concert tour by American pop-rock
band, OneRepublic in support of their third studio album, "Native" (2013).

 OneRepublic were joined on the Native Summer leg of the tour by, The Script and American Authors, and on the European "Native Fall Tour" leg by Kongos.

 The tour has traveled across five continents; Asia, Europe, Oceania, North America, and Africa.

 The tour began on April 2, 2013, in Milan, Italy and finished on September 20, 2015, in São Paulo, Brazil.
</item 8>

<item 9>
The material covers country, country-rock, folk-rock and bluegrass artists and releases. Oak Ridge Boys’ 2009 *The Boys Are Back* marked a return to secular
country, led by a White Stripes cover. Richie Furay helped form Buffalo Springfield and Poco, later joining the Souther–Hillman–Furay Band; Poco’s debut
featured his “Pickin’ Up the Pieces.” Other subjects include Buffalo Springfield’s final album, the Lonesome Pine F
</item 9>

<item 10>
From the Screen to Your Stereo
From the Screen to Your Stereo is an EP by A New Found Glory (now New Found Glory) released on 28 March 2000 by Drive-Thru Records.

 All the tracks are covers of songs from motion picture soundtracks.

 The album was pressed on 10" vinyl and released in three different colors: light marble blue, marble red, and white.

 The vinyl pressing featured a bonus track.

 In 2002, the album was released on a non-US split with the Japanese band Nicotine entitled Movie Addiction, where on this split, Nicotine also covered songs
from movies.

 In 2007 the band released a follow up, this time a full-length album titled "From the Screen to Your Stereo Part II".
</item 10>

<item 11>
Poco
Poco is an American country rock band originally formed by Richie Furay, Jim Messina and Rusty Young.

 Formed following the demise of Buffalo Springfield in 1968, Poco was part of the first wave of the West Coast country rock genre.

 The title of their first album, "Pickin' Up the Pieces", is a reference to the break-up of Buffalo Springfield.

 Throughout the years Poco has performed in various groupings, and is still active.
</item 11>

<item 12>
OK Go
OK Go is an American rock band originally from Chicago, Illinois, now based in Los Angeles, California.

 The band is composed of Damian Kulash (lead vocals, guitar), Tim Nordwind (bass guitar and vocals), Dan Konopka (drums and percussion) and Andy Ross (guitar,
keyboards and vocals), who joined them in 2005, replacing Andy Duncan.

 The band is known for its often quirky and elaborate one-take music videos.
</item 12>

<item 13>
Fastbacks
Fastbacks were a Seattle, Washington, punk rock band.

 Formed in 1979 by songwriter/guitarist Kurt Bloch (born August 28, 1960), and friends Lulu Gargiulo (guitar and vocals, born October 12, 1960) and Kim Warnick
(bass and vocals, born April 7, 1959), they disbanded in 2001.

 Their sound mixed a generally punk rock approach to vocals and sound textures with poppy tunes and strong musicianship.
</item 13>

<item 14>
New Found Glory
New Found Glory (formerly A New Found Glory) is an American rock band from Coral Springs, Florida, formed in 1997.

 The band currently consists of Jordan Pundik (lead vocals), Ian Grushka (bass guitar), Chad Gilbert (lead guitar, backing vocals), and Cyrus Bolooki (drums).

 Longtime rhythm guitarist and lyricist Steve Klein departed from the band in late 2013, following "personal differences."

 During their lengthy recording career, the band have released nine studio albums, one live album, two EPs, and three cover albums.
</item 14>

<item 15>
The Lumineers
The Lumineers are an American folk rock/Americana band based in Denver, Colorado.

 The founding members are Wesley Schultz (lead vocals, guitar) and Jeremiah Fraites (drums, percussion).

 Schultz and Fraites began writing and performing together in Ramsey, New Jersey in 2005.

 Cellist and vocalist Neyla Pekarek joined the band in 2010.

 The Lumineers emerged as one of the most popular folk rock/Americana artists during the revival of those genres and their growing popularity in the 2010s.

 The band's stripped back raw sound draws heavily from artists that influenced Schultz and Fraites such as Bruce Springsteen, Bob Dylan and Tom Petty.

 They are known for their energetic live shows and several international hit singles including "Ho Hey”, “Stubborn Love”, “Ophelia” and “Cleopatra”.

 The band has become one of the top touring bands in the U.S. and also sells out shows around the world.
</item 15>

<item 16>
Head Automatica
Head Automatica is an American rock band from Long Island, New York fronted by Daryl Palumbo (also of Glassjaw).
</item 16>

<item 17>
Back to the Beat (EP)
Back to the Beat was the first significant EP release by the Minneapolis based pop punk band Motion City Soundtrack.

 The EP was recorded in Sound In Motion Recordings and released by Modern Radio Records and includes tracks that were later re-released.

 "Throw Down", "Back to the Beat" and "Capital H" were re-released on a split EP with Schatzi.

 "Capital H" was re-released on Motion City Soundtrack's first album "I Am the Movie".

 At the time of recording, the band members differed from the Motion City Soundtrack line-up formed in 2002.

 They were Joshua Cain on guitar and vocals, Austin Lindstrom on bass guitar, Joel Habedank on drums and Justin Pierre on lead vocals, guitar and keyboard.
</item 17>

<item 18>
Chief (band)
Chief is a four-person band from Santa Monica, California, stationed in Los Angeles, California.

 Chief has released three singles entitled "Mighty Proud," "Breaking Walls", and "Night And Day," as well as an EP called "The Castle Is Gone" and their debut
and only full album, "Modern Rituals".

 All of these releases (except for the EP which was released under their own record label) have been via Domino Records.

 They have been compared to bands such as Coldplay and Local Natives by "The New York Times".

 The "Times" goes on to say "Mr. Koga can sound like the young Tom Petty."

 Other reviews of Chief have similarly been generally good.

 On June 14, 2011, they played their farewell show at The Troubadour but began performing together again one year later.
</item 18>

<item 19>
Local Natives
Local Natives (previously known as Cavil at Rest) is an American indie rock band based in Silver Lake, Los Angeles, California, United States.

 Their debut album, "Gorilla Manor", was first released in the UK in November 2009, and later released in the US on February 16, 2010.

 The album received mostly positive reviews and debuted in the Billboard 200 and at No. 3 in the New Artist Chart.

 Their second album, "Hummingbird", was released in January 2013.

 Their third album, "Sunlit Youth", was released in September 2016.
</item 19>

<item 20>
Relient K’s “My Girlfriend,” written by 15-year-old Matt Thiessen, began as “Marilyn Manson Ate My Girlfriend”; it reflects a friend’s rejection of
Christianity. Thiessen also co-wrote Switchfoot’s “Rebuild” with Jon Foreman. Fuel’s 2007 *Angels & Devils* was Toryn Green’s only album with the band; 2014’s
*Puppet Strings* returned Brett Scallions but lacked original members Carl Bell and
</item 20>
=== END ITEM id=ac9232d3344d0579 ===

=== ITEM id=25cdf76b5c1488bd ===
Gold sentences and facts:
Sentence 0: The previous department issued firearm for CHP officers is the Smith & Wesson Model 4006 TSW in . 40 S&W . As of August 2017 , the department has begun replacing the 4006 TSW with the Smith & Wesson M&P in . 40 S&W . Each CHP patrol vehicle is equipped with a Remington 870 Police Magnum 12 ‐ gauge shotgun and a Sig Sauer M400 rifle in 5.56 mm . Less Lethal options for officers include OC Pepper Spray and the PR - 24 Side Handle Baton . The ASP Expandable Straight Baton is authorized as an optional piece of equipment for officers completing their probationary year . Additionally , officers are authorized to carry the TASER X2 Defender . In early 2009 , officers have been allowed to mount tactical lights to their Smith & Wesson 4006 TSW pistols .
  Fact 0.0: The previous department-issued firearm for CHP officers is the Smith & Wesson Model 4006 TSW in .40 S&W.
  Fact 0.1: As of August 2017, the CHP department has begun replacing the Smith & Wesson 4006 TSW with the Smith & Wesson M&P in .40 S&W.
  Fact 0.2: Each CHP patrol vehicle is equipped with a Remington 870 Police Magnum 12-gauge shotgun.
  Fact 0.3: Each CHP patrol vehicle is equipped with a Sig Sauer M400 rifle in 5.56 mm.
  Fact 0.4: Less lethal options for CHP officers include OC Pepper Spray.
  Fact 0.5: Less lethal options for CHP officers include the PR-24 Side Handle Baton.
  Fact 0.6: The ASP Expandable Straight Baton is authorized as an optional piece of equipment for CHP officers completing their probationary year.
  Fact 0.7: CHP officers are authorized to carry the TASER X2 Defender.
  Fact 0.8: In early 2009, CHP officers were allowed to mount tactical lights to their Smith & Wesson 4006 TSW pistols.

Retrieved items:
<item 1>
California Highway Patrol
Early motorcycles used included Indian , Harley - Davidson and Henderson manufactured bikes during the 1920s and 30s ; though by 1941 the main manufacturers
used at the training academy were Harley - Davidson and Indian . In the 1970s CHP decided to renew their Harleys fleet and tested many motorcycles such as Honda
750 four , Suzuki 850 , Moto Guzzi and finally Kawasaki Z900 and then 1000C1 made famous in CHiPs . In 1998 CHP began using the BMW R1100RT - P , with features
including a helmet interface for communications , two batteries , and a top speed of 130 miles per hour ( 210 km / h ) . Vehicles ( edit ) California Highway
Patrol cruiser on display at Public Safety Day in Lakewood , California . The Department of General Services is responsible for selecting a vehicle based on
price , performance and payload capacity for the CHP . The bid specifications require a pursuit - rated , rear - wheel drive or all - wheel drive that can carry
at least 1,500 pounds , the approximate weight of four officers , their equipment , and the police vehicle equipment .
</item 1>

<item 2>
California Highway Patrol
Vehicles ( edit ) This section needs expansion . You can help by adding to it . ( September 2013 ) Origins ( edit ) When motor vehicles in California were first
seen as needing legislation , law enforcement agencies began to patrol using motorcycles , cars and trucks . Motorcycle officers in 1920 Fresno , started a
group to assist each other and promote road safety - the Joaquin Valley Traffic Officer 's Association - led by Harry Wilson who they elected as president .
They renamed themselves the California Association of Highway Patrolmen in 1921 , and became the California Highway Patrol in 1927 under the auspices of the
Department of Motor Vehicles . Motorcycles ( edit ) A motorcycle sergeant on the San Tomas Expressway near Benton Avenue in Santa Clara , California . Through
the public competitive bidding process , the Harley - Davidson motorcycle was selected as the primary enforcement motorcycle for the California Highway Patrol
in 2013 . These replacement enforcement motorcycles will replenish the Department 's aging motorcycle fleet . In a cost - saving move , the CHP previously
deferred the purchase of replacement motorcycles and has not purchased enforcement motorcycles since January 14 , 2011 .
</item 2>

<item 3>
California Highway Patrol
Weapons ( edit ) This section needs additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( September 2014 ) ( Learn how and when to remove this template message ) The previous department issued firearm for
CHP officers is the Smith & Wesson Model 4006 TSW in . 40 S&W . As of August 2017 , the department has begun replacing the 4006 TSW with the Smith & Wesson M&P
in . 40 S&W . Each CHP patrol vehicle is equipped with a Remington 870 Police Magnum 12 ‐ gauge shotgun and a Sig Sauer M400 rifle in 5.56 mm . Less Lethal
options for officers include OC Pepper Spray and the PR - 24 Side Handle Baton . The ASP Expandable Straight Baton is authorized as an optional piece of
equipment for officers completing their probationary year . Additionally , officers are authorized to carry the TASER X2 Defender . In early 2009 , officers
have been allowed to mount tactical lights to their Smith & Wesson 4006 TSW pistols .
</item 3>

<item 4>
California Highway Patrol
Contents ( hide ) 1 Highway patrol duties 2 Special responsibilities 3 Pay and pensions 4 Organization 4.1 Hierarchy 4.2 Field Organization 5 Rank structure 6
Traditions 7 Seven points of the CHP badge 8 Code of honor 9 Fallen officers 10 Mexico Liaison Unit 11 Scandals 11.1 Officer Peyer Scandal 11.2 Newhall incident
12 Mergers 13 Weapons 14 Vehicles 14.1 Origins 14.2 Motorcycles 14.3 Vehicles 14.4 Aircraft 15 Rogue officers 15.1 George Gwaltney 15.2 Craig Peyer 16 Media
references 17 Programs 17.1 Youth programs 17.2 Vehicle Theft Recognition and Awards Program 17.3 Other Programs 18 Origins of the California Highway Patrol 's
name 19 See also 20 References 20.1 Further reading 21 External links Highway Patrol duties ( edit ) The agency has jurisdiction over all California state
routes ( including all freeways and expressways ) , U.S. Highways , Interstate Highways and all public roads in unincorporated and incorporated parts of a
county .
</item 4>

<item 5>
California Highway Patrol
Legal jurisdiction As per operations jurisdiction Governing body California State Legislature Constituting instrument Senate Bill 869 Headquarters Sacramento ,
California Officers 7,608 ( as of 2016 ) Civilians 3,276 ( as of 2014 ) Commissioner responsible Warren Stanley Parent agency California State Transportation
Agency ( CALSTA ) Facilities Commands 8 Field Divisions 16 Commercial Enforcement Facilities 103 Area Offices Patrol cars Ford Explorer - based Police
Interceptor Utility Vehicle Dodge Charger - Police Ford Crown Victoria - Police Planes Cessna 206 Website http://www.chp.ca.gov http://www.chpcareers.com The
California Highway Patrol ( CHP ) is a law enforcement agency of the state of California . The primary mission of the CHP is to ensure safety and enforce
traffic laws on all California highways and county roads in unincorporated areas . The CHP promotes traffic safety by inspecting commercial vehicles , as well
as inspecting and certifying school buses , ambulances , and other specialized vehicles . The California State Legislature established the California Highway
Patrol as a branch of the Division of Motor Vehicles in the Department of Public Works , with legislation signed by Governor C. C. Young on August 14 , 1929 .
</item 5>

<item 6>
California Highway Patrol
Cold weather and utility uniforms are dark blue . California Highway Patrol campaign hat . Leather gear is black with brass snaps and buckles . Standard traffic
enforcement patrol vehicles are required by state law to have a white door with , in the case of the CHP , a star . The CHP operates traditional black and white
as well as all - white patrol vehicles . The California Highway Patrol is one of the few organizations to continue to use the older toll - free `` Zenith 1 ‐
2000 '' number . With the falling cost of telephone area code 800 and 888 numbers , most organizations have chosen to switch to one of the newer numbers and
discontinue use of the Zenith service , which requires operator assistance . The CHP 's traditions include its own radio codes , widely adopted by local
agencies . The most important is 11 ‐ 99 , which signifies that an officer needs emergency assistance or that an officer is down . In 1981 a charitable
foundation called the 11 ‐ 99 Foundation was founded to provide benefits and scholarships to officers and their families .
</item 6>

<item 7>
California Highway Patrol
As of July 2013 , CHP had not purchased patrol vehicles since January 2011 and their fleet was rapidly aging . On average , CHP patrol vehicles are driven
33,000 miles per year . Half of their 2,153 - vehicle fleet had over 100,000 miles as of June 2013 . After 100,000 miles the warranty on CHP vehicles expires ,
forcing CHP to pay for maintenance costs . In July 2013 , the CHP was authorized to purchase up to 751 new vehicles to begin replacing its aging fleet ,
starting with cars that have the highest mileage . Through a public , competitive bidding process , the Ford Police Interceptor Utility Vehicle ( Explorer ) was
selected as the new enforcement vehicle for the CHP in 2013 . The Ford Police Interceptor Utility Vehicle is All Wheel Drive and powered by a V6 , 3.7 Liter
engine . It is a Flex Fuel vehicle that can use gasoline or E85 and gets 16 mpg city and 21 mpg highway . Several Dodge Charger Police Packages were also
purchased for testing . The Ford Crown Victoria Police Interceptor averaged 16 mpg city and 24 mpg highway .
</item 7>

<item 8>
California Highway Patrol
California Highway Patrol - wikipedia California Highway Patrol Jump to : navigation , search This article is about the California Highway Patrol ( CHP ) . For
the California State Police ( CSP ) , see California State Police . California Highway Patrol CHP Patch CHP Door Shield CHP Badge CHP Logo Abbreviation CHP
Motto Safety , Service , and Security Agency overview Formed August 14 , 1929 ; 88 years ago ( 1929 - 08 - 14 ) Employees 10,551 ( as of 2014 ) Annual budget $2
billion ( as of 2014 ) Jurisdictional structure Operations jurisdiction California , ( ( U.S. ) ) Map of California Highway Patrol 's jurisdiction . Size
163,696 square miles ( 423,970 km ) Population 39,536,653 ( 2017 est . )
</item 8>

<item 9>
California Highway Patrol
This is because of their ability to carry a larger `` basic load '' of normal issue equipment , equipment that may be only in a few cars , and / or not carried
by patrol cars at all , in a more urban setting . Aircraft ( edit ) CHP AS 350 B3 in flight . The CHP utilizes both helicopters and fixed - wing aircraft . In
2017 the fleet consisted of : 15 Airbus Helicopters ( Eurocopter ) AS350B3 Squirrels 11 Cessna T206H Turbo Stationairs 4 Gippsaero GA8 TC - 320 Airvans 2 Hughes
( MD500 ) 369Ds 1 Cessna 182S Skylane 1 Raytheon ( Beechcraft ) B300 Super King Air Rogue officers ( edit ) George Gwaltney ( edit ) A former officer from
Barstow , was convicted on May 10 , 1984 , in federal court , for the on ‐ duty rape and slaying of 23 - year - old Robin Bishop on January 11 , 1982 .
</item 9>

<item 10>
California Highway Patrol
ESPN March 6 2008 Jump up ^ Game - warden shortage is about to get worse San Francisco Chronicle September 23 2007 Archived February 15 , 2012 , at the Wayback
Machine . Jump up ^ Lots of ocean , but few game wardens ! Sacramento Bee August 23 2007 Archived August 21 , 2007 , at the Wayback Machine . Jump up ^ Oregon
State Police Fish and Wildlife Division Archived 2012 - 07 - 31 at the Wayback Machine . Jump up ^ Division of Alaska Wildlife Troopers Jump up ^
http://smith-wessonforum.com/showthread.php?t=525162 ^ Jump up to : Mattos , Rick ( 2008 ) . California Highway Patrol . Charleston , SC : Arcadia Pub . ISBN
9780738556208 . Retrieved 2013 - 09 - 01 . Jump up ^ Carpenter , Susan ( 25 June 2013 ) . `` BMW 's R1200RT - P : Big , bad and packing heat '' . Los Angeles
Times . Retrieved 1 September 2013 .
</item 10>
=== END ITEM id=25cdf76b5c1488bd ===

=== ITEM id=f543b0456bac3b47 ===
Gold sentences and facts:
Sentence 0: The Sahara ( Arabic : الصحراء الكبرى ‎ , aṣ - ṣaḥrāʼ al - kubrá , ' the Great Desert ' ) is the largest hot desert and the third largest desert in the world after Antarctica and the Arctic . Its area of 9,200,000 square kilometres ( 3,600,000 sq mi ) is comparable to the area of China or the United States . The name ' Sahara ' is derived from dialectal Arabic word for `` desert '' , ṣaḥra ( صحرا / ˈsʕaħra / ) .
  Fact 0.0: The Sahara is a desert.
  Fact 0.1: The Sahara's Arabic name is الصحراء الكبرى, transliterated aṣ-ṣaḥrāʼ al-kubrá, meaning 'the Great Desert'.
  Fact 0.2: The Sahara is the largest hot desert in the world.
  Fact 0.3: The Sahara is the third largest desert in the world, after Antarctica and the Arctic.
  Fact 0.4: The Sahara's area is 9,200,000 square kilometres (3,600,000 sq mi).
  Fact 0.5: The Sahara's area is comparable to the area of China.
  Fact 0.6: The Sahara's area is comparable to the area of the United States.
  Fact 0.7: The name 'Sahara' is derived from a dialectal Arabic word for 'desert'.
  Fact 0.8: The dialectal Arabic word is ṣaḥra (صحرا).

Retrieved items:
<item 1>
Sahara
Of the 9,000,000 square kilometres ( 3,500,000 sq mi ) of desert land in the Sahara , an area of about 2,800,000 square kilometres ( 1,100,000 sq mi ) ( about
31 % of the total area ) receives an annual average rainfall amount of 10 millimetres ( 0.4 in ) or less , while some 1,500,000 square kilometres ( 580,000 sq
mi ) ( about 17 % of the total area ) receives an average of 5 millimetres ( 0.2 in ) or less . The annual average rainfall is virtually zero over a wide area
of some 1,000,000 square kilometres ( 390,000 sq mi ) in the eastern Sahara comprising deserts of : Libya , Egypt and Sudan ( Tazirbu , Kufra , Dakhla , Kharga
, Farafra , Siwa , Asyut , Sohag , Luxor , Aswan , Abu Simbel , Wadi Halfa ) where the long - term mean approximates 0.5 millimetres ( 0.02 in ) per year .
</item 1>

<item 2>
Sahara
At present ( 2000 AD ) , we are in a dry period , but it is expected that the Sahara will become green again in 15000 years ( 17000 AD ) . When the North
African monsoon is at its strongest annual precipitation and subsequent vegetation in the Sahara region increase , resulting in conditions commonly referred to
as the `` green Sahara '' . For a relatively weak North African monsoon , the opposite is true , with decreased annual precipitation and less vegetation
resulting in a phase of the Sahara climate cycle known as the `` desert Sahara '' . The idea that changes in insolation ( solar heating ) caused by long - term
changes in the Earth 's orbit are a controlling factor for the long - term variations in the strength of monsoon patterns across the globe was first suggested
by Rudolf Spitaler in the late nineteenth century , The hypothesis was later formally proposed and tested by the meteorologist John Kutzbach in 1981 . Kutzbach
's ideas about the impacts of insolation on global monsoonal patterns have become widely accepted today as the underlying driver of long term monsoonal cycles .
</item 2>

<item 3>
Sahara
The southern limit of the Sahara is indicated botanically by the southern limit of Cornulaca monacantha ( a drought - tolerant member of the Chenopodiaceae ) ,
or northern limit of Cenchrus biflorus , a grass typical of the Sahel . According to climatic criteria , the southern limit of the Sahara corresponds to the 150
mm ( 5.9 in ) isohyet of annual precipitation ( this is a long - term average , since precipitation varies annually ) . Important cities located in the Sahara
include Nouakchott , the capital of Mauritania ; Tamanrasset , Ouargla , Béchar , Hassi Messaoud , Ghardaïa , and El Oued in Algeria ; Timbuktu in Mali ; Agadez
in Niger ; Ghat in Libya ; and Faya - Largeau in Chad . Climate The Sahara is the world 's largest low - latitude hot desert . The area is located in the horse
latitudes under the subtropical ridge , a significant belt of semi-permanent subtropical warm - core high pressure where the air from upper levels of the
troposphere tends to sink towards the ground .
</item 3>

<item 4>
Sahara
Indeed , the extreme aridity of the Sahara can not be only explained by the subtropical high pressure . The Atlas Mountains , found in Algeria , Morocco and
Tunisia also help to enhance the aridity of the northern part of the desert . These major mountain ranges act as a barrier causing a strong rain shadow effect
on the leeward side by dropping much of the humidity brought by atmospheric disturbances along the polar front which affects the surrounding Mediterranean
climates . The primary source of rain in the Sahara is the Intertropical Convergence Zone , a continuous belt of low - pressure systems near the equator which
bring the brief , short and irregular rainy season to the Sahel and southern Sahara . Rainfall in this giant desert has to overcome the physical and atmospheric
barriers that normally prevent the production of precipitation . The harsh climate of the Sahara is characterized by : extremely low , unreliable , highly
erratic rainfall ; extremely high sunshine duration values ; high temperatures year - round ; negligible rates of relative humidity ; a significant diurnal
temperature variation ; and extremely high levels of potential evaporation which are the highest recorded worldwide . Temperature The sky is usually clear above
the desert and the sunshine duration is extremely high everywhere in the Sahara .
</item 4>

<item 5>
Earth rainfall climatology
Most of Australia is semi-arid or desert , making it the world 's driest continent . Australia 's rainfall is mainly regulated by the movement of the monsoon
trough during the summer rainy season , with lesser amounts falling during the winter and spring in its southernmost sections . Almost whole North Africa is
semi-arid , arid or hyper - arid , containing the Sahara Desert which is the largest hot desert in the world , while central Africa ( known as Sub-Saharan
Africa ) sees an annual rainy season regulated by the movement of the intertropical convergence zone or monsoon trough , though the Sahel Belt located at the
south of the Sahara Desert knows an extremely intense and a nearly permanent dry season and only receives minimum summer rainfall . Across Asia , a large annual
rainfall minimum , composed primarily of deserts , stretches from the Gobi Desert in Mongolia west - southwest through Pakistan and Iran into the Arabian Desert
in Saudi Arabia . In Asia , rainfall is favored across its southern portion from India east and northeast across the Philippines and southern China into Japan
due to the monsoon advecting moisture primarily from the Indian Ocean into the region . Similar , but weaker , monsoon circulations are present over North
America and Australia .
</item 5>

<item 6>
Sahara
Sahara The Great Desert Desert A satellite image of the Sahara by NASA World Wind Countries Algeria , Chad , Egypt , Libya , Mali , Mauritania , Morocco , Niger
, Sudan , Tunisia Highest point Emi Koussi 3,415 m ( 11,204 ft ) - coordinates 19 ° 47 ′ 36 '' N 18 ° 33 ′ 6 '' E ﻿ / ﻿ 19.79333 ° N 18.55167 ° E ﻿ / 19.79333 ;
18.55167 Lowest point Qattara Depression − 133 m ( − 436 ft ) - coordinates 30 ° 0 ′ 0 '' N 27 ° 5 ′ 0 '' E ﻿ / ﻿ 30.00000 ° N 27.08333 ° E ﻿ / 30.00000 ;
27.08333 Length 4,800 km ( 2,983 mi ) , E / W Width 1,800 km ( 1,118 mi ) , N / S Area 9,200,000 km ( 3,552,140 sq mi ) Biome Desert This article contains
Arabic text .
</item 6>

<item 7>
Sahara
The desert comprises much of North Africa , excluding the fertile region on the Mediterranean Sea coast , the Atlas Mountains of the Maghreb , and the Nile
Valley in Egypt and Sudan . It stretches from the Red Sea in the east and the Mediterranean in the north to the Atlantic Ocean in the west , where the landscape
gradually changes from desert to coastal plains . To the south , it is bounded by the Sahel , a belt of semi-arid tropical savanna around the Niger River valley
and the Sudan Region of Sub-Saharan Africa . The Sahara can be divided into several regions including : the western Sahara , the central Ahaggar Mountains , the
Tibesti Mountains , the Aïr Mountains , the Ténéré desert , and the Libyan Desert . For several hundred thousand years , the Sahara has alternated between
desert and savanna grassland in a 41,000 year cycle caused by changes ( `` precession '' ) in the Earth 's axis as it rotates around the sun , which change the
location of the North African Monsoon . It is next expected to become green in about 15,000 years ( 17,000 AD ) .
</item 7>

<item 8>
Sahara
Sahara Overland . Trailblazer Guides . Wade , Lizzie ( 2015 ) . Drones and Satellites Spot Lost Civilizations in Unlikely Places . Science ( American
Association for the Advancement of Science ) . DOI : 10.1126 / science. aaa7864 . External links Find more aboutSaharaat Wikipedia 's sister projects
Definitions from Wiktionary Media from Wikimedia Commons Travel guide from Wikivoyage About Sahara subsurface hydrology and planned usage of the aquifers World
deserts Desert Desertification List of deserts List of deserts by area Africa Algerian Bayuda Blue Chalbi Danakil Djurab Eastern Ferlo Farafra ( White )
Kalahari Libyan Moçâmedes Namib Nubian Nyiri Owami Richtersveld Sahara Tanezrouft Ténéré Western Asia Ad - Dahna Akshi Arabian Aral Karakum Aralkum Badain Jaran
Betpak - Dala Cholistan Dasht - e Kavir Dasht - e Khash Dasht - e Leili Dasht - e Loot Dasht - e Margo Dasht - e Naomid
</item 8>

<item 9>
Sahara
See also Arid Lands Information Network List of deserts List of deserts by area Neolithic Subpluvial Sahara Conservation Fund Sahara Sea Saharan explorers
References Jump up ^ `` Largest Desert in the World '' . Retrieved 30 December 2011 . Jump up ^ Cook , Kerry H. ; Vizy , Edward K. ( 2015 ) . `` Detection and
Analysis of an Amplified Warming of the Sahara Desert '' . Journal of Climate. 28 : 6560 . doi : 10.1175 / JCLI - D - 14 - 00230.1 . Jump up ^ `` Sahara . ''
Online Etymology Dictionary . Douglas Harper , Historian . Retrieved 25 June 2007 . Jump up ^ `` English - Arabic online dictionary '' . Online.ectaco.co.uk. 28
December 2006 . Retrieved 12 June 2010 . Jump up ^ Wehr , Hans ( 1994 ) . A Dictionary of Modern Written Arabic ( Arabic - English ) ( 4th ed . ) . Wiesbaden :
Otto Harrassowitz . p. 589 .
</item 9>

<item 10>
Sahara
Without proper rendering support , you may see question marks , boxes , or other symbols . Play media This video over the Sahara and the Middle East was taken
by the crew of Expedition 29 on board the International Space Station . Tadrart Acacus desert in western Libya , part of the Sahara . The top image shows the
Safsaf Oasis on the surface of the Sahara . The bottom ( using radar ) is the rock layer underneath , revealing black channels cut by the meandering of an
ancient river that once fed the oasis . The Sahara ( Arabic : الصحراء الكبرى ‎ , aṣ - ṣaḥrāʼ al - kubrá , ' the Great Desert ' ) is the largest hot desert and
the third largest desert in the world after Antarctica and the Arctic . Its area of 9,200,000 square kilometres ( 3,600,000 sq mi ) is comparable to the area of
China or the United States . The name ' Sahara ' is derived from dialectal Arabic word for `` desert '' , ṣaḥra ( صحرا / ˈsʕaħra / ) .
</item 10>

<item 11>
Sahara
Wind or rare rainfall shape the desert features : sand dunes , dune fields , sand seas , stone plateaus , gravel plains ( reg ) , dry valleys ( wadi ) , dry
lakes ( oued ) , and salt flats ( shatt or chott ) . Unusual landforms include the Richat Structure in Mauritania . Several deeply dissected mountains , many
volcanic , rise from the desert , including the Aïr Mountains , Ahaggar Mountains , Saharan Atlas , Tibesti Mountains , Adrar des Iforas , and the Red Sea hills
. The highest peak in the Sahara is Emi Koussi , a shield volcano in the Tibesti range of northern Chad . The central Sahara is hyperarid , with sparse
vegetation . The northern and southern reaches of the desert , along with the highlands , have areas of sparse grassland and desert shrub , with trees and
taller shrubs in wadis , where moisture collects . In the central , hyperarid region , there are many subdivisions of the great desert : Tanezrouft , the Ténéré
, the Libyan Desert , the Eastern Desert , the Nubian Desert and others .
</item 11>

<item 12>
Sahara
Lake Victoria only recently became the source of the White Nile and dried out almost completely around 15 kya . The sudden subsequent movement of the ITCZ
southwards with a Heinrich event ( a sudden cooling followed by a slower warming ) , linked to changes with the El Niño - Southern Oscillation cycle , led to a
rapid drying out of the Saharan and Arabian regions , which quickly became desert . This is linked to a marked decline in the scale of the Nile floods between
2700 and 2100 BC . Ecoregions The major topographic features of the Saharan region . The Sahara comprises several distinct ecoregions . With their variations in
temperature , rainfall , elevation , and soil , these regions harbor distinct communities of plants and animals . The Atlantic coastal desert is a narrow strip
along the Atlantic coast where fog generated offshore by the cool Canary Current provides sufficient moisture to sustain a variety of lichens , succulents , and
shrubs . It covers an area of 39,900 square kilometers ( 15,400 sq mi ) in the south of Morocco and Mauritania .
</item 12>

<item 13>
Sahara
Following inter-pluvial arid periods , the Sahara area then reverts to desert conditions and the flora and fauna are forced to retreat northwards to the Atlas
Mountains , southwards into West Africa , or eastwards into the Nile Valley . This separates populations of some of the species in areas with different climates
, forcing them to adapt , possibly giving rise to allopatric speciation . It is also proposed that humans accelerated the drying out period from 6,000 -- 2,500
BC by pastoralists overgrazing available grassland . Evidence for cycles The growth of speleothems ( which requires rainwater ) was detected in Hol - Zakh ,
Ashalim , Even - Sid , Ma'ale - ha - Meyshar , Ktora Cracks , Nagev Tzavoa Cave , and elsewhere , and has allowing tracking of prehistoric rainfall . The Red
Sea coastal route was extremely arid before 140 and after 115 kya . Slightly wetter conditions appear at 90 -- 87 kya , but it still was just one tenth the
rainfall around 125 kya .
</item 13>

<item 14>
Sahara
. Wiesbaden : Otto Harrassowitz . p. 589 . ISBN 0 - 87950 - 003 - 4 . Jump up ^ al - Ba'labakkī , Rūḥī ( 2002 ) . al - Mawrid : Qāmūs ' Arabī - Inklīzī ( in
Arabic ) ( 16th ed . ) . Beirut : Dār al - ' Ilm lil - Malāyīn . p. 689 . Jump up ^ Strahler , Arthur N. and Strahler , Alan H. ( 1987 ) Modern Physical
Geography Third Edition . New York : John Wiley & Sons . ISBN 0471850640 . p. 347 ^ Jump up to : `` Sahara desert '' . Terrestrial Ecoregions . World Wildlife
Fund . Retrieved 30 December 2007 . Jump up ^ Wickens , Gerald E. ( 1998 ) Ecophysiology of Economic Plants in Arid and Semi-Arid Lands . Springer , Berlin .
</item 14>

<item 15>
Sahara
The North Saharan steppe and woodlands is along the northern desert , next to the Mediterranean forests , woodlands , and scrub ecoregions of the northern
Maghreb and Cyrenaica . Winter rains sustain shrublands and dry woodlands that form a transition between the Mediterranean climate regions to the north and the
hyper - arid Sahara proper to the south . It covers 1,675,300 square kilometers ( 646,840 sq mi ) in Algeria , Egypt , Libya , Mauritania , Morocco , and
Tunisia . The Sahara Desert ecoregion covers the hyper - arid central portion of the Sahara where rainfall is minimal and sporadic . Vegetation is rare , and
this ecoregion consists mostly of sand dunes ( erg , chech , raoui ) , stone plateaus ( hamadas ) , gravel plains ( reg ) , dry valleys ( wadis ) , and salt
flats . It covers 4,639,900 square kilometres ( 1,791,500 sq mi ) of : Algeria , Chad , Egypt , Libya , Mali , Mauritania , Niger , and Sudan .
</item 15>

<item 16>
Sahara
Most of the desert enjoys more than 3,600 h of bright sunshine annually or over 82 % of the time , and a wide area in the eastern part experiences in excess of
4,000 h of bright sunshine a year or over 91 % of the time . The highest values are very close to the theoretical maximum value . A value of 4,300 h or 98 % of
the time would be recorded in Upper Egypt ( Aswan , Luxor ) and in the Nubian Desert ( Wadi Halfa ) . The annual average direct solar irradiation is around
2,800 kWh / ( m year ) in the Great Desert . The Sahara has a huge potential for solar energy production . Sahara desert The constantly high position of the sun
, the extremely low relative humidity , and the lack of vegetation and rainfall make the Great Desert the hottest continuously large area worldwide , and the
hottest place on Earth during summer in some spots . The average high temperature exceeds 38 to 40 ° C or 100.4 to 104.0 ° F during the hottest month nearly
everywhere in the desert except at very high altitudes .
</item 16>

<item 17>
Sahara
Oases support some life forms in extremely arid deserts . An intense Saharan dust storm sent a massive dust plume northwestward over the Atlantic Ocean on 2
March 2003 Butte naturally sculpted by the wind The Sahara covers large parts of Algeria , Chad , Egypt , Libya , Mali , Mauritania , Niger , Western Sahara ,
Sudan and Tunisia . It covers 9 million square kilometres ( 3,500,000 sq mi ) , amounting to 31 % of Africa . If all areas with a mean annual precipitation of
less than 250 mm were included , the Sahara would be 11 million square kilometres ( 4,200,000 sq mi ) . It is one of three distinct physiographic provinces of
the African massive physiographic division . The Sahara is mainly rocky hamada ( stone plateaus ) , Ergs ( sand seas - large areas covered with sand dunes )
form only a minor part , but many of the sand dunes are over 180 metres ( 590 ft ) high .
</item 17>

<item 18>
Sahara
These schemes often lead to soil degradation and salinization . Researchers from Hacettepe University ( Yücekutlu , N. et al. , 2011 ) have reported that
Saharan soil may have bio-available iron and also some essential macro and micro nutrient elements suitable for use as fertilizer for growing wheat . History
People lived on the edge of the desert thousands of years ago since the end of the last glacial period . The Sahara was then a much wetter place than it is
today . Over 30,000 petroglyphs of river animals such as crocodiles survive , with half found in the Tassili n'Ajjer in southeast Algeria . Fossils of dinosaurs
, including Afrovenator , Jobaria and Ouranosaurus , have also been found here . The modern Sahara , though , is not lush in vegetation , except in the Nile
Valley , at a few oases , and in the northern highlands , where Mediterranean plants such as the olive tree are found to grow .
</item 18>

<item 19>
Sahara
The Saharan halophytics cover 54,000 square kilometres ( 21,000 sq mi ) including : the Qattara and Siwa depressions in northern Egypt , the Tunisian salt lakes
of central Tunisia , Chott Melghir in Algeria , and smaller areas of Algeria , Mauritania , and the southern part of Morocco . The Tanezrouft is one of the
harshest regions on Earth as well as one of the hottest and driest parts of the Sahara , with no vegetation and very little life . It is along the borders of
Algeria , Niger ) ) and Mali , west of the Hoggar mountains . Flora and fauna The flora of the Sahara is highly diversified based on the bio-geographical
characteristics of this vast desert . Floristically , the Sahara has three zones based on the amount of rainfall received -- the Northern ( Mediterranean ) ,
Central and Southern Zones . There are two transitional zones -- the Mediterranean - Sahara transition and the Sahel transition zone . The Saharan flora
comprises around 2800 species of vascular plants . Approximately a quarter of these are endemic . About half of these species are common to the flora of the
Arabian deserts .
</item 19>

<item 20>
Sahara
In the southern Negev Desert speleothems did not grow between 185 -- 140 kya ( MIS 6 ) , 110 -- 90 ( MIS 5.4 -- 5.2 ) , nor after 85 kya nor during most of the
interglacial period ( MIS 5.1 ) , the glacial period and Holocene . This suggests that the southern Negev was arid to hyper - arid in these periods . During the
Last Glacial Maximum ( LGM ) the Sahara desert was more extensive than it is now with the extent of the tropical forests being greatly reduced , and the lower
temperatures reduced the strength of the Hadley Cell . This is a climate cell which causes rising tropical air of the Inter-Tropical Convergence Zone ( ITCZ )
to bring rain to the tropics , while dry descending air , at about 20 degrees north , flows back to the equator and brings desert conditions to this region . It
is associated with high rates of wind - blown mineral dust , and these dust levels are found as expected in marine cores from the north tropical Atlantic .
</item 20>
=== END ITEM id=f543b0456bac3b47 ===
