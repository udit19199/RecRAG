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

=== ITEM id=196d8b26cb6019d5 ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded on March 19, 1958.
  Fact 0.2: Warner Bros. Records was founded 60 years ago.
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: Warner Bros. Records is self-distributed in the US.
  Fact 0.5: Warner Bros. Records is distributed outside the US by WEA International.
  Fact 0.6: Rhino Entertainment Company handles the re-issues of Warner Bros. Records.
  Fact 0.7: The genre of Warner Bros. Records is listed as Various.
  Fact 0.8: Warner Bros. Records has country of origin United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: Warner Bros. Records has the official website warnerbrosrecords.com.
Sentence 1: ``'Til I Gain Control Again ''is a country song written by Rodney Crowell and originally recorded by Emmylou Harris in 1975. The song was included on her 1975 studio album Elite Hotel and was performed by Alison Krauss in 2016 as part of a tribute album to Harris titled: The Life & Songs of Emmylou Harris. The song was covered by Willie Nelson on his`` Greatest Hits (& Some That Will Be)'', a compilation album by country artist Willie Nelson released in 1981 as a double - LP. The song was later covered by Crystal Gayle in 1982 and Blue Rodeo in 1993. Crowell recorded his own version of the song on his 1981 self - titled album. It was also covered by Van Morrison on his Pay the Devil Album out in 2006. The gothic band This Mortal Coil covered this song on their album Blood released on April 22, 1991.
  Fact 1.0: 'Til I Gain Control Again is a country song.
  Fact 1.1: 'Til I Gain Control Again was written by Rodney Crowell.
  Fact 1.2: 'Til I Gain Control Again was originally recorded by Emmylou Harris in 1975.
  Fact 1.3: 'Til I Gain Control Again was included on Emmylou Harris's 1975 studio album Elite Hotel.
  Fact 1.4: Alison Krauss performed 'Til I Gain Control Again in 2016.
  Fact 1.5: Alison Krauss's 2016 performance was part of a tribute album to Emmylou Harris titled The Life & Songs of Emmylou Harris.
  Fact 1.6: Willie Nelson covered 'Til I Gain Control Again on his Greatest Hits (& Some That Will Be).
  Fact 1.7: Greatest Hits (& Some That Will Be) is a compilation album by country artist Willie Nelson.
  Fact 1.8: Greatest Hits (& Some That Will Be) was released in 1981 as a double-LP.
  Fact 1.9: Crystal Gayle covered 'Til I Gain Control Again in 1982.
  Fact 1.10: Blue Rodeo covered 'Til I Gain Control Again in 1993.
  Fact 1.11: Rodney Crowell recorded his own version of 'Til I Gain Control Again.
  Fact 1.12: Rodney Crowell's version was on his 1981 self-titled album.
  Fact 1.13: Van Morrison covered 'Til I Gain Control Again.
  Fact 1.14: Van Morrison's cover was on his Pay the Devil album.
  Fact 1.15: The Pay the Devil album was released in 2006.
  Fact 1.16: The gothic band This Mortal Coil covered 'Til I Gain Control Again.
  Fact 1.17: This Mortal Coil's cover was on their album Blood.
  Fact 1.18: The album Blood by This Mortal Coil was released on April 22, 1991.
Sentence 2: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson. When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
  Fact 2.0: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell.
  Fact 2.1: Ain't Living Long Like This was released in 1978 by Warner Bros. Records.
  Fact 2.2: Ain't Living Long Like This failed to enter the Top Country Albums chart.
  Fact 2.3: The songs 'Elvira', 'Baby Better Start Turnin' 'Em Down', and '(Now and Then, There's) A Fool Such as I' were released as singles.
  Fact 2.4: The singles 'Elvira', 'Baby Better Start Turnin' 'Em Down', and '(Now and Then, There's) A Fool Such as I' all failed to chart within the top 40.
  Fact 2.5: Ain't Living Long Like This is considered one of Crowell's best and most influential albums.
  Fact 2.6: Brett Hartenbach of Allmusic said the album "not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer".
  Fact 2.7: Most of the songs on Ain't Living Long Like This were later covered by other artists, including The Oak Ridge Boys and Alan Jackson.
  Fact 2.8: When the album was re-released in 2002, the font on the cover was enlarged to make it more legible.

Retrieved items:
<item 1>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 1>

<item 2>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 2>

<item 3>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 3>

<item 4>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 4>

<item 5>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 5>

<item 6>
'Til I Gain Control Again
``'Til I Gain Control Again ''is a country song written by Rodney Crowell and originally recorded by Emmylou Harris in 1975. The song was included on her 1975
studio album Elite Hotel and was performed by Alison Krauss in 2016 as part of a tribute album to Harris titled: The Life & Songs of Emmylou Harris. The song
was covered by Willie Nelson on his`` Greatest Hits (& Some That Will Be)'', a compilation album by country artist Willie Nelson released in 1981 as a double -
LP. The song was later covered by Crystal Gayle in 1982 and Blue Rodeo in 1993. Crowell recorded his own version of the song on his 1981 self - titled album. It
was also covered by Van Morrison on his Pay the Devil Album out in 2006. The gothic band This Mortal Coil covered this song on their album Blood released on
April 22, 1991.
</item 6>

<item 7>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 7>

<item 8>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 8>

<item 9>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 9>

<item 10>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 10>

<item 11>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 11>

<item 12>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 12>

<item 13>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 13>

<item 14>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 14>

<item 15>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 15>

<item 16>
Con-Test
MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a
near-absence of promotion for both records.
</item 16>

<item 17>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 17>

<item 18>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 18>

<item 19>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 19>

<item 20>
Till dom ensamma
Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
</item 20>
=== END ITEM id=196d8b26cb6019d5 ===

=== ITEM id=719b5fa1bc7c0693 ===
Gold sentences and facts:
Sentence 0: Cathay Pacific Flight 780 was a flight from Surabaya Juanda International Airport in Indonesia to Hong Kong International Airport on 13 April 2010. There were 309 passengers and a crew of 13 on board. As Flight 780 neared Hong Kong the crew were unable to change the thrust output of the engines. The aircraft, an Airbus A330-342, landed at almost twice the speed of a normal landing, suffering minor damage. The 57 passengers who sustained injuries were hurt in the ensuing slide evacuation; one of them received serious injuries.
  Fact 0.0: Cathay Pacific Flight 780 was a flight from Surabaya Juanda International Airport in Indonesia to Hong Kong International Airport on 13 April 2010.
  Fact 0.1: There were 309 passengers and a crew of 13 on board Cathay Pacific Flight 780.
  Fact 0.2: As Flight 780 neared Hong Kong, the crew were unable to change the thrust output of the engines.
  Fact 0.3: The aircraft, an Airbus A330-342, landed at almost twice the speed of a normal landing.
  Fact 0.4: The aircraft suffered minor damage when it landed.
  Fact 0.5: The 57 passengers who sustained injuries were hurt in the ensuing slide evacuation.
  Fact 0.6: One of the injured passengers received serious injuries.
Sentence 1: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 1.0: The official name of Timor-Leste is Democratic Republic of Timor - Leste.
  Fact 1.1: The name in Tetum is Repúblika Demokrátika Timór Lorosa'e, and in Portuguese is República Democrática de Timor - Leste.
  Fact 1.2: Timor-Leste's motto is Unidade, Acção, Progresso (Portuguese), Unidade, Asaun, Progresu (Tetum), meaning "Unity, Action, Progress" in English.
  Fact 1.3: Timor-Leste's anthem is Pátria (Portuguese), meaning "Fatherland" in English.
  Fact 1.4: The capital and largest city of Timor-Leste is Dili.
  Fact 1.5: Dili is located at coordinates 8° 20′ S 125° 20′ E (8.34° S 125.34° E).
  Fact 1.6: The official languages of Timor-Leste are Tetum and Portuguese.
  Fact 1.7: Timor-Leste has 15 national languages: Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai and Tokodede.
  Fact 1.8: In 2010, 96.9% of Timor-Leste's population was Roman Catholic.
  Fact 1.9: In 2010, 3.1% of Timor-Leste's population followed other religions.
  Fact 1.10: The demonyms of Timor-Leste are East Timorese and Timorese, and informally Maubere.
  Fact 1.11: Timor-Leste is a unitary semi-presidential constitutional republic.
  Fact 1.12: The president of Timor-Leste is Francisco Guterres.
  Fact 1.13: The prime minister of Timor-Leste is Mari Alkatiri.
  Fact 1.14: The legislature of Timor-Leste is the National Parliament.
  Fact 1.15: Timor-Leste was formed as Portuguese Timor in the 16th century.
  Fact 1.16: Timor-Leste declared independence on 28 November 1975.
  Fact 1.17: Indonesia annexed Timor-Leste on 17 July 1976.
  Fact 1.18: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 1.19: Timor-Leste's independence was restored on 20 May 2002.
  Fact 1.20: Timor-Leste's total area is 15,410 km² (5,950 sq mi), ranked 154th; its water area is negligible.
  Fact 1.21: Timor-Leste's population in the 2015 census was 1,167,242.
  Fact 1.22: Timor-Leste's population density is 78 per km² (202.0 per sq mi).
  Fact 1.23: Timor-Leste's GDP (PPP) 2017 estimate total is $4.567 billion.
  Fact 1.24: Timor-Leste's GDP (PPP) 2017 estimate per capita is $5,479, ranked 148th.
  Fact 1.25: Timor-Leste's GDP (nominal) 2014 estimate total is $2.498 billion.
  Fact 1.26: Timor-Leste's GDP (nominal) 2014 estimate per capita is $3,330.
  Fact 1.27: Timor-Leste's HDI in 2015 was 0.605, medium, ranked 133rd.
  Fact 1.28: The currency of Timor-Leste is the United States Dollar (USD).
  Fact 1.29: Timor-Leste's time zone is UTC + 9.
  Fact 1.30: Timor-Leste drives on the left.
  Fact 1.31: Timor-Leste's calling code is +670.
  Fact 1.32: Timor-Leste's ISO 3166 code is TL.
  Fact 1.33: Timor-Leste's internet TLD is .tl.
  Fact 1.34: Timor-Leste's website is timor-leste.gov.tl.
  Fact 1.35: Fifteen further "national languages" are recognised by the Constitution of Timor-Leste.
  Fact 1.36: Centavo coins are also used in Timor-Leste.
  Fact 1.37: The tp internet TLD has been phased out.
Sentence 2: BULLET::::- On 4 March 2006, Lion Air Flight 8987, a McDonnell Douglas MD-82, crashed after landing at Juanda International Airport. Reverse thrust was used during landing, although the left thrust reverser was stated to be out of service. This caused the aircraft to veer to the right and skid off the runway, coming to rest about from the approach end of the runway. There were no fatalities, but the aircraft was badly damaged and later written off.
  Fact 2.0: On 4 March 2006, Lion Air Flight 8987, a McDonnell Douglas MD-82, crashed after landing at Juanda International Airport.
  Fact 2.1: Reverse thrust was used during the landing of Lion Air Flight 8987, although the left thrust reverser was stated to be out of service.
  Fact 2.2: The aircraft veered to the right and skidded off the runway, coming to rest about from the approach end of the runway.
  Fact 2.3: There were no fatalities in the Lion Air Flight 8987 crash.
  Fact 2.4: The aircraft in the Lion Air Flight 8987 crash was badly damaged and later written off.
Sentence 3: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 3.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005.
  Fact 3.1: The commission was officially created to investigate acts of violence that occurred around the 1999 independence referendum in East Timor.
  Fact 3.2: The commission sought to find the "conclusive truth" behind the events.
  Fact 3.3: After holding private hearings and document reviews, the commission handed in its final report on July 15, 2008.
  Fact 3.4: The commission handed its final report to the presidents of both nations.
  Fact 3.5: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 3.6: The report provided the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor.
  Fact 3.7: The commission is notable for being the first modern truth commission to be bilateral.

Retrieved items:
<item 1>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 1>

<item 2>
Amílcar Cabral International Airport
Amílcar Cabral International Airport , also known as Sal International Airport, is the main international airport of Cabo Verde. The airport is named after the
revolutionary leader Amílcar Cabral. It is located two km west-southwest from Espargos on Sal Island. Sal was the main hub for the national airline, TACV; now
it serves as a base for carrier Cabo Verde Express. This airport was also one of NASA's locations for a facility to handle the Space Shuttle after reentering
from orbit.
</item 2>

<item 3>
Lion Air
BULLET::::- On 4 March 2006, Lion Air Flight 8987, a McDonnell Douglas MD-82, crashed after landing at Juanda International Airport. Reverse thrust was used
during landing, although the left thrust reverser was stated to be out of service. This caused the aircraft to veer to the right and skid off the runway, coming
to rest about from the approach end of the runway. There were no fatalities, but the aircraft was badly damaged and later written off.
</item 3>

<item 4>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 4>

<item 5>
United Nations Security Council Resolution 1264
United Nations Security Council resolution 1264, adopted unanimously on 15 September 1999, after recalling previous resolutions on East Timor (Timor-Leste), the
Council authorised the establishment of the multinational International Force for East Timor (INTERFET) to restore peace and security in the territory,
facilitate humanitarian assistance and protect the United Nations Mission in East Timor (UNAMET).
</item 5>

<item 6>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 6>

<item 7>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 7>

<item 8>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 8>

<item 9>
East Timor
567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States
Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national
languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
</item 9>

<item 10>
Tsili Tsili Airfield
Tsili Tsili (Tsile-Tsile) Airfield is a former World War II airfield in Morobe Province, Papua New Guinea. The airfield was abandoned after the war and today
has almost totally returned to its natural state.
</item 10>
=== END ITEM id=719b5fa1bc7c0693 ===

=== ITEM id=b7e2b92f807c7baf ===
Gold sentences and facts:
Sentence 0: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 0.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 0.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg.
  Fact 0.2: Dessau-Roßlau is a neighboring district-free city of Wittenberg.
  Fact 0.3: Potsdam-Mittelmark is a neighboring district of Wittenberg.
  Fact 0.4: Teltow-Fläming is a neighboring district of Wittenberg.
  Fact 0.5: Elbe-Elster is a neighboring district of Wittenberg.
  Fact 0.6: Potsdam-Mittelmark, Teltow-Fläming, and Elbe-Elster are in Brandenburg.
  Fact 0.7: Nordsachsen is a neighboring district of Wittenberg.
  Fact 0.8: Nordsachsen is in the Free State of Saxony.
Sentence 1: Nuestra Señora de la Porteria Parish Church (also "Our Lady of the Gate Parish Church"), commonly known as Daraga Church, is a Roman Catholic Church in the municipality of Daraga, Albay, Philippines under the jurisdiction of the Roman Catholic Diocese of Legazpi. The church was built by the Franciscans in 1772 under the patronage of the Our Lady of the Gate. Certain church sections were declared as a National Cultural Treasure of the Philippines in 2007.
  Fact 1.0: Nuestra Señora de la Porteria Parish Church is also known as "Our Lady of the Gate Parish Church".
  Fact 1.1: Nuestra Señora de la Porteria Parish Church is commonly known as Daraga Church.
  Fact 1.2: Nuestra Señora de la Porteria Parish Church is a Roman Catholic Church.
  Fact 1.3: Nuestra Señora de la Porteria Parish Church is in the municipality of Daraga, Albay, Philippines.
  Fact 1.4: Nuestra Señora de la Porteria Parish Church is under the jurisdiction of the Roman Catholic Diocese of Legazpi.
  Fact 1.5: Nuestra Señora de la Porteria Parish Church was built by the Franciscans.
  Fact 1.6: Nuestra Señora de la Porteria Parish Church was built in 1772.
  Fact 1.7: Nuestra Señora de la Porteria Parish Church was built under the patronage of Our Lady of the Gate.
  Fact 1.8: Certain sections of Nuestra Señora de la Porteria Parish Church were declared a National Cultural Treasure of the Philippines.
  Fact 1.9: Certain sections of Nuestra Señora de la Porteria Parish Church were declared a National Cultural Treasure of the Philippines in 2007.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther.
  Fact 2.1: Jan Hus attempted to reform the Catholic Church before Luther.
  Fact 2.2: Peter Waldo attempted to reform the Catholic Church before Luther.
  Fact 2.3: John Wycliffe attempted to reform the Catholic Church before Luther.
  Fact 2.4: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.5: Luther began by criticising the sale of indulgences.
  Fact 2.6: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.7: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.8: The Protestant Reformation incorporated doctrinal changes, including a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.9: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.10: The core motivation behind the doctrinal changes of the Reformation was theological.
  Fact 2.11: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.12: Another factor in the Reformation was the Western Schism, which eroded loyalty to the Papacy.
  Fact 2.13: Another factor in the Reformation was the perceived corruption of the Roman Curia.
  Fact 2.14: Another factor in the Reformation was the impact of humanism.
  Fact 2.15: Another factor in the Reformation was the new learning of the Renaissance, which questioned much traditional thought.
Sentence 3: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 3.0: Martin Luther harshly polemicized against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 3.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 3.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 3.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 3.4: Luther was a firm adherent of the Immaculate Conception some three hundred years before its dogmatization.
  Fact 3.5: The Immaculate Conception was dogmatized by Pope Pius IX in 1854.
  Fact 3.6: Others maintain that Luther changed his position on the Immaculate Conception in later years.
  Fact 3.7: At that time, the Immaculate Conception was undefined in the Church.
  Fact 3.8: Luther maintained the sinlessness of Mary throughout her life.
  Fact 3.9: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 3.10: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 3.11: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 3.12: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 3.13: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary.
  Fact 3.14: Luther's preaching and argument about the veneration of Mary ranged from childlike piety to sophisticated polemics.
  Fact 3.15: Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 3.16: Luther's views on Mary are linked to the consequences of his Christocentric theology for liturgy and piety.
  Fact 3.17: Luther, while revering Mary, came to criticize the "Papists" for blurring the line between high admiration of the grace of God wherever it is seen in a human being and religious service given to another creature.
  Fact 3.18: Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 3.19: Luther considered the Roman Catholic practice of making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 3.20: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 3.21: The sermon was preached at Wittenberg.
  Fact 3.22: The sermon was preached only a month before Luther's death.

Retrieved items:
<item 1>
Marian reforms
The Marian reforms of 107 BC were a group of military reforms initiated by Gaius Marius, a statesman and general of the Roman Republic.
</item 1>

<item 2>
Daraga Church
Nuestra Señora de la Porteria Parish Church (also "Our Lady of the Gate Parish Church"), commonly known as Daraga Church, is a Roman Catholic Church in the
municipality of Daraga, Albay, Philippines under the jurisdiction of the Roman Catholic Diocese of Legazpi. The church was built by the Franciscans in 1772
under the patronage of the Our Lady of the Gate. Certain church sections were declared as a National Cultural Treasure of the Philippines in 2007.
</item 2>

<item 3>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 3>

<item 4>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 4>

<item 5>
Family Rosary Crusade (TV program)
The Family Rosary Crusade is a multi-media based ministry in the Philippines. In the 1950s, Reverend Father Fr. Patrick Peyton, CSC came to the Philippines upon
the invitation of the Dominican Fathers, or Order of Preachers, to conduct and speak on his worldwide efforts to promote the praying of the Family Rosary all
over the world. Father Peyton was warmly welcomed in the Philippines and from thereon, his mission has grown and expanded all over the country. Father Peyton
died in 1992, but his mission in the Philippines continues to date with programs airing in various radio and television networks.
</item 5>

<item 6>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 6>

<item 7>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 7>

<item 8>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 8>

<item 9>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 9>

<item 10>
Bacarra Church
Bacarra Church is a Roman Catholic church located in the municipality of Bacarra, Ilocos Norte, Philippines under the jurisdiction of the Roman Catholic Diocese
of Laoag. The church was founded by the Augustinians, who dedicated it to St. Andrew.
</item 10>
=== END ITEM id=b7e2b92f807c7baf ===

=== ITEM id=79f9f27245200316 ===
Gold sentences and facts:
Sentence 0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 0.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes called the "Carolingian Renaissance".
  Fact 0.1: Literacy increased during the Carolingian Renaissance.
  Fact 0.2: Development in the arts, architecture and jurisprudence increased during the Carolingian Renaissance.
  Fact 0.3: Liturgical and scriptural studies developed during the Carolingian Renaissance.
  Fact 0.4: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 0.5: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 0.6: Charlemagne's chancery used a new script known today as Carolingian minuscule.
  Fact 0.7: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 0.8: Charlemagne sponsored changes in church liturgy.
  Fact 0.9: Charlemagne imposed the Roman form of church service on his domains.
  Fact 0.10: Charlemagne imposed the Gregorian chant in liturgical music for the churches.
  Fact 0.11: An important activity for scholars in this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 0.12: This copying, correcting, and dissemination aimed at encouraging learning.
  Fact 0.13: New works on religious topics were produced in this period.
  Fact 0.14: Schoolbooks were also produced in this period.
  Fact 0.15: Grammarians of the period modified the Latin language.
  Fact 0.16: They changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 0.17: By the reign of Charlemagne, the language had diverged so much from Classical Latin that it was later called Medieval Latin.
Sentence 1: Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards from 774 and Holy Roman Emperor from 800. He united much of Europe during the early Middle Ages. He was the first recognised emperor in western Europe since the fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
  Fact 1.0: Charlemagne, also called Charles the Great, lived from 2 April 742 to 28 January 814.
  Fact 1.1: Charlemagne was numbered Charles I.
  Fact 1.2: Charlemagne was King of the Franks from 768.
  Fact 1.3: Charlemagne was King of the Lombards from 774.
  Fact 1.4: Charlemagne was Holy Roman Emperor from 800.
  Fact 1.5: Charlemagne united much of Europe during the early Middle Ages.
  Fact 1.6: Charlemagne was the first recognised emperor in western Europe since the fall of the Western Roman Empire three centuries earlier.
  Fact 1.7: The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
Sentence 2: Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''. Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
  Fact 2.0: Sylvester is a name derived from the Latin adjective silvestris.
  Fact 2.1: The Latin adjective silvestris means "wooded" or "wild".
  Fact 2.2: Silvestris derives from the noun silva meaning "woodland".
  Fact 2.3: Classical Latin spells Sylvester with i.
  Fact 2.4: In Classical Latin, y represented a separate sound distinct from i.
  Fact 2.5: The Classical Latin y sound was not a native Latin sound but was used in transcriptions of foreign words.
  Fact 2.6: After the Classical period, y came to be pronounced as i.
  Fact 2.7: Spellings with Sylv- in place of Silv- date from after the Classical period.

Retrieved items:
<item 1>
Holy Roman Emperor
Emperor of the Holy Roman Empire Romanorum Imperator Imperial Double - headed Reichsadler used by the Habsburg emperors of the early modern period Last in
Office Francis II 5 July 1792 -- 6 August 1806 Details Style His Imperial Majesty First monarch Charlemagne Last monarch Francis II Formation 25 December 800
Abolition 6 August 1806 Appointer see Coronation of the Holy Roman Emperor
</item 1>

<item 2>
Roman (given name)
Roman is a male first name. It has distant origins dating back to the Roman Empire and the Latin language. It comes from the Latin word ``romanus '', which
means`` of Rome''. In this initial sense, the title ``Roman ''means`` a citizen of the Roman Empire'', a man of Roman (or Byzantine) culture, Latin or Greek.
The name day festival for Roman may take place on different days depending on the country.
</item 2>

<item 3>
Julia Livilla
Julia Livilla was the youngest great-granddaughter of Emperor Augustus, great-niece and adoptive granddaughter of the Emperor Tiberius, sister of the Emperor
Caligula, niece of the Emperor Claudius, and through her eldest sister Agrippina the Younger, maternal aunt of the Emperor Nero. In most ancient literary
sources, on inscriptions and on coins, she is simply called "Julia". It is possible that she dropped the use of her cognomen after the "damnatio memoriae" of
her paternal aunt Livilla (sister of Germanicus and Claudius) after whom she was named. However, on her sepulchral inscription, she is explicitly named
"Livilla, daughter of Germanicus", which suggests that in her time she was called either "Julia" or "Livilla".
</item 3>

<item 4>
Middle Ages
The coronation of Charlemagne as emperor on Christmas Day 800 is regarded as a turning point in medieval history, marking a return of the Western Roman Empire,
since the new emperor ruled over much of the area previously controlled by the western emperors. It also marks a change in Charlemagne's relationship with the
Byzantine Empire, as the assumption of the imperial title by the Carolingians asserted their equivalence to the Byzantine state. There were several differences
between the newly established Carolingian Empire and both the older Western Roman Empire and the concurrent Byzantine Empire. The Frankish lands were rural in
character, with only a few small cities. Most of the people were peasants settled on small farms. Little trade existed and much of that was with the British
Isles and Scandinavia, in contrast to the older Roman Empire with its trading networks centred on the Mediterranean. The empire was administered by an itinerant
court that travelled with the emperor, as well as approximately 300 imperial officials called counts, who administered the counties the empire had been divided
into. Clergy and local bishops served as officials, as well as the imperial officials called missi dominici, who served as roving inspectors and
troubleshooters.
</item 4>

<item 5>
Sylvester
Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''.
Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions
of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
</item 5>

<item 6>
Septimius Severus
Septimius Severus (; ; 11 April 145 – 4 February 211), also known as Severus, was Roman emperor from 193 to 211. He was born in Leptis Magna in the Roman
province of Africa. As a young man he advanced through the "cursus honorum"—the customary succession of offices—under the reigns of Marcus Aurelius and
Commodus. Severus seized power after the death of Emperor Pertinax in 193 during the Year of the Five Emperors.
</item 6>

<item 7>
Heresy
Constantine the Great, who along with Licinius had decreed toleration of Christianity in the Roman Empire by what is commonly called the "Edict of Milan", and
was the first Roman Emperor baptized, set precedents for later policy. By Roman law the Emperor was Pontifex Maximus, the high priest of the College of Pontiffs
(Collegium Pontificum) of all recognized religions in ancient Rome. To put an end to the doctrinal debate initiated by Arius, Constantine called the first of
what would afterwards be called the ecumenical councils and then enforced orthodoxy by Imperial authority.
</item 7>

<item 8>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 8>

<item 9>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774 and Holy Roman Emperor from 800. He united much of Europe during the early Middle Ages. He was the first recognised emperor in western Europe since the
fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
</item 9>

<item 10>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774, and Holy Roman Emperor from 800. He united much of western and central Europe during the early Middle Ages. He was the first recognized emperor to
rule from western Europe since the fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the
Carolingian Empire. He was later invalidly canonized by the antipope Paschal III.
</item 10>
=== END ITEM id=79f9f27245200316 ===

=== ITEM id=87b0c529f5d1b03a ===
Gold sentences and facts:
Sentence 0: The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013, and one day a week in 2015.
  Fact 0.0: The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park.
  Fact 0.1: The Daily News was formerly published seven days a week.
  Fact 0.2: The Daily News at one point had a circulation of 67,000.
  Fact 0.3: The 67,000 circulation figure included five zoned editions which no longer exist.
  Fact 0.4: The Daily News is distributed in red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces.
  Fact 0.5: As of April 7, 2009, the paper ceased to be published as 'The Palo Alto Daily News'.
  Fact 0.6: As of April 7, 2009, the paper was consolidated with other San Francisco Peninsula 'Daily News' titles.
  Fact 0.7: After April 7, 2009, the paper published five days a week, Tuesday through Saturday.
  Fact 0.8: Weekday editions of the paper were delivered to selected homes.
  Fact 0.9: The Daily News continued to publish daily online.
  Fact 0.10: The Daily News cut its print edition back to three days a week in 2013.
  Fact 0.11: The Daily News cut its print edition back to one day a week in 2015.
Sentence 1: In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
  Fact 1.0: In December 2013, the Herald's parent company Media News Group merged to become Digital First Media.
  Fact 1.1: In the year after December 2013, the Herald underwent a 'reorganization plan'.
  Fact 1.2: The Herald's reorganization plan included a redesign of both the newspaper and website.
  Fact 1.3: The Herald's reorganization plan included the move of newspaper production out-of-area.
  Fact 1.4: The Herald's reorganization plan included a change in editor.

Retrieved items:
<item 1>
The Sun (United Kingdom)
Murdoch has responded to some of the arguments against the newspaper by saying that critics are "snobs" who want to "impose their tastes on everyone else",
while MacKenzie claims the same critics are people who, if they ever had a "popular idea", would have to "go and lie down in a dark room for half an hour". Both
have pointed to the huge commercial success of the Sun in this period and its establishment as Britain's top-selling newspaper, claiming that they are "giving
the public what they want". This conclusion is disputed by critics. John Pilger has said that a late-1970s edition of the Daily Mirror, which replaced the usual
celebrity and domestic political news items with an entire issue devoted to his own front-line reporting of the genocide in Pol Pot's Cambodia, not only outsold
The Sun on the day it was issued but became the only edition of the Daily Mirror to ever sell every single copy issued throughout the country, something never
achieved by The Sun.
</item 1>

<item 2>
The Daily News (Palo Alto)
The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven
days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in
red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo
Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday
editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013,
and one day a week in 2015.
</item 2>

<item 3>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 3>

<item 4>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 4>

<item 5>
The Washington Post
The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of
the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for
the District of Columbia, Maryland, and Virginia.
</item 5>

<item 6>
Haarlems Dagblad
The Haarlems Dagblad is a regional newspaper in Haarlem, Netherlands. It makes claim to being the newspaper with the oldest publishing history in the world,
even if this claim is based on its (forced) merger with another title.
</item 6>

<item 7>
Daily Reporter (Greenfield, Indiana)
The Daily Reporter is an American daily newspaper published Mondays through Saturdays in Greenfield, Indiana. It is owned by Home News Enterprises.
</item 7>

<item 8>
Ann Arbor, Michigan
The Ann Arbor News, owned by the Michigan-based Booth Newspapers chain, is the major daily newspaper serving Ann Arbor and the rest of Washtenaw County. The
newspaper ended its 174-year print run in 2009, due to economic difficulties. It was replaced by AnnArbor.com, but returned to a limited print publication under
its former name in 2013. Another Ann Arbor-based publication that has ceased production was the Ann Arbor Paper, a free monthly. Ann Arbor has been said to be
the first significant city to lose its only daily paper. The Ann Arbor Chronicle, an online newspaper, covered local news, including meetings of the library
board, county commission, and DDA until September 3, 2014.
</item 8>

<item 9>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 9>

<item 10>
Nieuwsblad van het Noorden
The Nieuwsblad van het Noorden (; "Newspaper of the North") is a former regional daily newspaper from the city of Groningen in the Netherlands. It was published
from 1888 to 2002, when it was merged with the "Groninger Dagblad" and the "Drentse Courant" into the "Dagblad van het Noorden", which published its first
edition on 2 April 2002.
</item 10>
=== END ITEM id=87b0c529f5d1b03a ===
