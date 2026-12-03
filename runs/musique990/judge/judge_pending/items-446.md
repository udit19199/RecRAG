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

=== ITEM id=be45cb0b3b4af407 ===
Gold sentences and facts:
Sentence 0: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 0.0: The Right Stuff Records is a reissue record label.
  Fact 0.1: The Right Stuff Records was part of EMI.
  Fact 0.2: EMI is now owned by Universal Music Group.
  Fact 0.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 1: MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
  Fact 1.0: MCA Records was an American record label owned by MCA Inc.
  Fact 1.1: MCA Inc. later gave way to the larger MCA Music Entertainment Group.
  Fact 1.2: MCA Music Entertainment Group is now Universal Music Group.
  Fact 1.3: MCA Records was part of MCA Music Entertainment Group until its dissolution in 2003.
  Fact 1.4: MCA Records' country division is MCA Nashville.
  Fact 1.5: MCA Nashville is a still active imprint of Universal Music Group Nashville.
Sentence 2: MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a near-absence of promotion for both records.
  Fact 2.0: MCA Records picked up the reissue rights for 'Con-Test' in 1986.
  Fact 2.1: MCA Records picked up the reissue rights for Nash's 'American Band-ages' in 1986.
  Fact 2.2: The abrupt change in record labels led to a near-absence of promotion for both records.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: The party of Gaspar de Portolà camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 3.4: There are two different versions of the naming of the city.
  Fact 3.5: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.6: The feast day of Saint Monica is actually May 4.
  Fact 3.7: Another version says the city was named by Juan Crespí on account of a pair of springs.
  Fact 3.8: The pair of springs, the Kuruvungna Springs (Serra Springs), were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 1>

<item 2>
Landing Cove
Landing Cove () is a cove north of Conroy Point on the northwest side of Moe Island in the South Orkney Islands, Antarctica. It was so named by the UK Antarctic
Place-Names Committee because the cove provides the only possible landing place for small boats on the island.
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
More Protein
More Protein is a record label started by Boy George and Jeremy Healy in 1989. It was created after finding a label to release the Jeremy Healy produced E-Zee
Possee song Everything Starts With an 'E', which attained notoriety through its explicit discussion of drugs, proved impossible.
</item 4>

<item 5>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 5>

<item 6>
Con-Test
MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a
near-absence of promotion for both records.
</item 6>

<item 7>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 7>

<item 8>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 8>

<item 9>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 9>

<item 10>
Beyond Warped Live Music Series
Beyond Warped Live Music Series is a Dualdisc DVD/CD by the Huntington Beach, California punk rock band Guttermouth, released in 2005 by Immergent Records. The
DVD side of the disc contains a 9-song live performance by the band on the 2004 Warped Tour, filmed in high definition and mixed in 5.1 Dolby surround sound. It
also contains audio tracks of the studio album versions of each song from the setlist. The CD side of the disc contains the studio album versions of all 9 songs
from the setlist. Some of the songs are mistitled on the album sleeve and DVD menus.
</item 10>

<item 11>
John Holland Group
The John Holland Group is a construction, tunnelling, rail, building and services provider with operations in Australia, New Zealand, South East Asia and the
Middle East. Headquartered in Melbourne, it is a 100% owned subsidiary of China Communications Construction Company, a Chinese state owned enterprise.
</item 11>

<item 12>
King Kobra III
King Kobra III, released in 1988 on New Renaissance Records, was the first and last album by the Edwards, Michael-Phillips, Northrup, Hart and Appice line-up of
King Kobra. After the demise of the original line-up, remaining members Carmine Appice and David Michael-Phillips teamed up with Johnny Edwards, Jeff Northrup
and Larry Hart, all 3 members of the Sacramento, CA band Northrup at the time.
</item 12>

<item 13>
Conrad Mountains
The Conrad Mountains ( ) are a narrow chain of mountains, long, located between the Gagarin Mountains and Mount Dallmann in Queen Maud Land, Antarctica. The
Conrad Mountains are a subrange of the Orvin Mountains. With its summit at , the massive Sandeggtind Peak forms the highest point in the Conrad Mountains.
</item 13>

<item 14>
The Breakfast Club (radio show)
The Breakfast Club is an American syndicated radio show based in New York City hosted by DJ Envy, Angela Yee and Charlamagne tha God. It currently airs in 50
plus markets around the country and on REVOLT every morning. Common topics of discussion on the show are celebrity gossip (especially in the hip hop industry),
progressive politics, sexual and dating issues.
</item 14>

<item 15>
Post-punk
During the initial punk era, a variety of entrepreneurs interested in local punk-influenced music scenes began founding independent record labels, including
Rough Trade (founded by record shop owner Geoff Travis) and Factory (founded by Manchester-based television personality Tony Wilson). By 1977, groups began
pointedly pursuing methods of releasing music independently , an idea disseminated in particular by the Buzzcocks' release of their Spiral Scratch EP on their
own label as well as the self-released 1977 singles of Desperate Bicycles. These DIY imperatives would help form the production and distribution infrastructure
of post-punk and the indie music scene that later blossomed in the mid-1980s.
</item 15>

<item 16>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 16>

<item 17>
Focus (Chico Freeman album)
Focus is an album by American jazz saxophonist Chico Freeman featuring Arthur Blythe recorded in 1994 and released on the Contemporary label.
</item 17>

<item 18>
Unexploded
Unexploded is the name of a one-man rock band as well as the alias of its singer-songwriter member. Founded in 2002, Unexploded was asked to perform at several
festivals in 2004, but settled for releases on 2 compilations; one in Japan on Stargate Recordings Antenna Volume One in company with amongst others Bill
Laswell.
</item 18>

<item 19>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 19>

<item 20>
Board of Longitude
The Commissioners for the Discovery of the Longitude at Sea, or more popularly Board of Longitude, was a British government body formed in 1714 to administer a
scheme of prizes intended to encourage innovators to solve the problem of finding longitude at sea.
</item 20>

<item 21>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 21>

<item 22>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 22>

<item 23>
Pathology (band)
Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation).
The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death
metal label.
</item 23>

<item 24>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 24>

<item 25>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 25>

<item 26>
Stanley Theater (Jersey City, New Jersey)
In 1983, the building was purchased by the Watch Tower Society for use as a convention and assembly hall for Jehovah's Witnesses. Thousands of Witness
volunteers worked over a nine - month period to renovate the theater. Beginning in October 2012, the theater underwent further renovation by over 2,000 Witness
volunteers from across the United States.
</item 26>

<item 27>
Webex
Subrah Iyar, and Min Zhu founded WebEx in 1995. Neel Kamal co-created the video conference call software under the name VideoTouch, which was later renamed to
WebEx. (The WebEx name was origninally trademarked by Mark Eppley of Traveling Software for an offline browser software product originally developed and named
by a company called "Milktruck". Zhu had co-founded Future Labs (one of the first companies to produce multi-point document-collaboration software) in 1991. Zhu
met Iyar, then a vice-president and general manager of Quarterdeck, when Quarterdeck acquired Future Labs in 1996. Iyar became president of Future Labs, which
had become a Quarterdeck subsidiary, and the same year Iyar and Zhu went on to co-found WebEx. On March 15, 2007, Cisco Systems announced it would acquire WebEx
for $3.2 billion.
</item 27>

<item 28>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 28>

<item 29>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 29>

<item 30>
Bone Thugs-n-Harmony
Due to conflicts within the group, longtime members Krayzie Bone and Wish Bone officially left the group in April 2011 to work with their independent label, The
Life Entertainment. They would later return, officially re-unifying the group. In August 2013, however, Layzie Bone announced that he would be stepping aside to
work more on his solo career. In the same month, BTNH signed with eOne Entertainment (formerly known as Koch Records), who they had previously partnered with to
release 2006's Thug Stories. Layzie Bone has since re-united with the group. On April 28th the entire group performed a show in Biloxi, MS along with Juvenile &
Nelly. On June 1st of 2018, Bone Thugs will be reuniting for a show just outside Boston, Massachusetts, at the Wonderland Ballroom in Revere, MA.
</item 30>

<item 31>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 31>

<item 32>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 32>

<item 33>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 33>

<item 34>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 34>

<item 35>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 35>

<item 36>
Ellahy Amen Records
Ellahy Amen Records is an American-French independent avant-garde record label, launched in 2002 by former Pigface member and experimental/avant-garde musician
Leila Bela. The record label is based both in Paris, France and Austin, Texas, United States. Currently, the label has three artists signed to the roster.
</item 36>

<item 37>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 37>

<item 38>
Pete Townshend Live BAM 1993
Pete Townshend Live BAM 1993 is a live recording by Pete Townshend. The music was recorded at the Brooklyn Academy of Music, Brooklyn, N.Y., on 7 August 1993
and a double CD released 11 August 2003 by UK company Eel Pie Recording Productions Ltd. The concert took place during Townshend's "Psychoderelict" tour and the
CD features the entire "Psychoderlict" performance as well as selections from Townshend's catalogue.
</item 38>

<item 39>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 39>

<item 40>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 40>

<item 41>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 41>

<item 42>
Fischerspooner
Fischerspooner is an electroclash duo and performance troupe formed in 1998 in New York City. The name is a combination of the founders' last names, Warren
Fischer and Casey Spooner.
</item 42>

<item 43>
Kanye West
On January 5, 2012, West announced his establishment of the creative content company DONDA, named after his late mother Donda West. In his announcement, West
proclaimed that the company would "pick up where Steve Jobs left off"; DONDA would operate as "a design company which will galvanize amazing thinkers in a
creative space to bounce their dreams and ideas" with the "goal to make products and experiences that people want and can afford." West is notoriously secretive
about the company's operations, maintaining neither an official website nor a social media presence. In stating DONDA's creative philosophy, West articulated
the need to "put creatives in a room together with like minds" in order to "simplify and aesthetically improve everything we see, taste, touch, and feel.".
Contemporary critics have noted the consistent minimalistic aesthetic exhibited throughout DONDA creative projects.
</item 43>

<item 44>
Burning Man
Burning Man is organized by the Burning Man Project, a non-profit organization that, in 2014, succeeded a for - profit limited liability company (Black Rock
City, LLC) that was formed in 1997 to represent the event's organizers, and is now considered a subsidiary of the non-profit organization. In 2010, 51,515
people attended Burning Man. Attendance in 2011 was capped at 50,000 participants and the event sold out on July 24; the attendance rose to 70,000 in 2015.
Smaller regional events inspired by the principles of Burning Man have been held internationally; some of these events are also officially endorsed by the
Burning Man Project as regional branches of the event.
</item 44>

<item 45>
COSCO International Holdings
COSCO International Holdings Limited () is the subsidiary of COSCO (Hong Kong) Group (COSCO Hong Kong's parent company is COSCO Group). It is engaged in ship
trading and supplying services. It is headquartered in Hong Kong and it was listed in the Hong Kong Stock Exchange in 1992.
</item 45>

<item 46>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 46>

<item 47>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 47>

<item 48>
East Coasting
East Coasting is an album by Charles Mingus, recorded and released in 1957. It was reissued on CD with bonus takes in 1993.
</item 48>

<item 49>
David Kristian
David Kristian has been involved in audio for media since the early 1980s, when he first started work as an animation and experimental filmmaker at a
New-Brunswick, Canada TV station. Upon relocating to Montreal, Kristian decided to abandon film-making in order to focus on a music career, first as a solo
artist, then as the keyboardist and synthesist for the group Psyche, with whom he recorded "The Influence" in Germany.
</item 49>

<item 50>
Danko Jones
Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox
(drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
</item 50>

<item 51>
Harmony Point
Harmony Point is a point which lies close west of Harmony Cove and forms the western extremity of Nelson Island, in the South Shetland Islands of Antarctica. It
was charted in 1935 by Discovery Investigations personnel on the "Discovery II", and named from association with Harmony Cove.
</item 51>

<item 52>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 52>

<item 53>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 53>

<item 54>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 54>

<item 55>
Anla Courtis
Alan Courtis was born in Buenos Aires, Argentina on February 22, 1972. He studied classical guitar, piano, theory and composition. He holds a degree in
Communication Science from the University of Buenos Aires, where he currently runs an annual music workshop. He played electric guitar in diverse bands and in
1993 he co-founded the group Reynols. With this group he has released more than one hundred CDs and vinyls worldwide in labels like Trente Oiseaux, Digital
Narcis, Drone Records, Locust, Sedimental, Beta-Lactam Ring Records, Celebrate Psi Phenomenon, RRR, Audiobot Records, Roaratorio, JDK, Reverse, Matching Head,
American Tapes, Last Visible Dog, Carbon Records, Mikroton, etc.
</item 55>

<item 56>
The Lost Trident Sessions
The Lost Trident Sessions is a studio album by jazz fusion group the Mahavishnu Orchestra, released on 21 September 1999 through Sony Music Entertainment. It
was originally recorded in June 1973 at Trident Studios but was not released until 26 years later. According to the album's detailed liner notes, in November
1998 Columbia Records producer Bob Belden stumbled upon two quarter-inch tapes in Columbia's Los Angeles vault whilst gathering material for a remastered
reissue of the Mahavishnu Orchestra's 1973 album "Birds of Fire". The tapes were otherwise unlabelled besides the recording location, but upon further
inspection, they were revealed to be the two-track mixes for what would have been the Mahavishnu Orchestra's third studio album at the time.
</item 56>

<item 57>
Civil Rights Congress
The Civil Rights Congress (CRC) was a United States civil rights organization, formed in 1946 at a national conference for radicals and disbanded in 1956. It
succeeded the International Labor Defense, the National Federation for Constitutional Liberties, and the National Negro Congress, serving as a defense
organization. Beginning about 1948, it became involved in representing African Americans sentenced to death and other highly prominent cases, in part to
highlight racial injustice in the United States. After Rosa Lee Ingram and her two teenage sons were sentenced in Georgia, the CRC conducted a national appeals
campaign on their behalf, their first for African Americans.
</item 57>

<item 58>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 58>

<item 59>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 59>

<item 60>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 60>

<item 61>
Defunkt
Defunkt is a musical group founded by trombonist/singer Joseph Bowie 1978 in New York City, United States, and still active. Their music touches on elements of
punk rock, funk and jazz.
</item 61>

<item 62>
Dell
Dell previously had its headquarters in the Arboretum complex in northern Austin, Texas. In 1989 Dell occupied 127,000 square feet (11,800 m2) in the Arboretum
complex. In 1990, Dell had 1,200 employees in its headquarters. In 1993, Dell submitted a document to Round Rock officials, titled "Dell Computer Corporate
Headquarters, Round Rock, Texas, May 1993 Schematic Design." Despite the filing, during that year the company said that it was not going to move its
headquarters. In 1994, Dell announced that it was moving most of its employees out of the Arboretum, but that it was going to continue to occupy the top floor
of the Arboretum and that the company's official headquarters address would continue to be the Arboretum. The top floor continued to hold Dell's board room,
demonstration center, and visitor meeting room. Less than one month prior to August 29, 1994, Dell moved 1,100 customer support and telephone sales employees to
Round Rock. Dell's lease in the Arboretum had been scheduled to expire in 1994.
</item 62>

<item 63>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 63>

<item 64>
Sonic Youth Recordings
Sonic Youth Recordings (sometimes referred to as SYR) is a record label established by American alternative rock band Sonic Youth in 1996. SYR was set up to
allow the band to release records by themselves and their friends without the commercial pressures of a major label. As a result, the work on this label tends
towards free improvisation and experimental music.
</item 64>

<item 65>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 65>

<item 66>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 66>

<item 67>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 67>

<item 68>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 68>

<item 69>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 69>

<item 70>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 70>

<item 71>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 71>

<item 72>
Lamb of God (band)
In 1994, guitarists Mark Morton and Matt Conner, bassist John Campbell and drummer Chris Adler started a band named Burn the Priest. The band members knew each
other from the college they were all attending, Virginia Commonwealth University, in Richmond, Virginia. Morton and Conner left the band soon after its
inception to pursue a master's degree and work on other bands respectively. Adler and Campbell replaced Morton with Abe Spear. For the next five years, the band
practiced in Richmond and around Virginia. In 1995, the band released its self-titled first demo. After the demo, Burn the Priest recorded two split EPs with
Agents of Satan and ZED respectively. After the band's first three demos, Burn the Priest added vocalist Randall Blythe to its line up.
</item 72>

<item 73>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 73>

<item 74>
African Guitar Summit
The nine musicians rehearsed and arranged for three days, sharing stories and experiences. On the fourth day the group debuted in a concert at CBC's Glenn Gould
Studio. The following three days were spent in CBC Studio 211 recording their self-titled CD. Everything was recorded live off the floor, in one or two takes.
</item 74>

<item 75>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 75>

<item 76>
Live in Oklahoma 1976
Live in Oklahoma 1976 is a live album by the American Funk band Bootsy's Rubber Band. The album was released in 2001 and represents a collaborative effort
between the Funk To The Max label, based in the Netherlands, and Bootzilla Records in the U.S.. The performance was recorded while Bootsy's Rubber Band was the
support act (along with Sly and the Family Stone) for headliners Parliament-Funkadelic.
</item 76>

<item 77>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 77>

<item 78>
Never Too Loud
Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning
record producer Nick Raskulinecz.
</item 78>

<item 79>
Cool It Now
With the group now signed to MCA Records, "Cool It Now" (and the album from which it came) was given more extensive and widespread promotion than any single
from their previous album (which had been released through a smaller, independent label), and helped bring the group a bigger fan base. The song was the group's
first top 10 pop single, peaking at number four on the pop chart, and their second number one R&B hit.
</item 79>

<item 80>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 80>

<item 81>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 81>

<item 82>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 82>

<item 83>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 83>

<item 84>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 84>

<item 85>
Immanu El
Immanu El started as a musical experiment in 2004 by 16-year-old Claes Strängberg, who was soon joined by his twin brother Per and friends David Lillberg,
Jonatan Josefsson. After a few concerts in Sweden, supporting such bands as Logh and Loney, Dear, Immanu El was booked to perform at Rookiefestivalen in
Hultsfred, a festival hosted by Hultsfredsfestivalen (Rockparty) - the biggest Swedish music festival at the time and an opportunity for unsigned bands to
perform at a major event. The band released their first demo EP titled "Killerwhale" in 2005, before they signed with Swedish independent record label And the
Sound Records and Japanese label Thomason Sounds (Inpartmaint) in 2006.
</item 85>

<item 86>
Conway, Pennsylvania
Conway is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. At the 2010 census, the borough had a total population of
2,176.
</item 86>

<item 87>
Camp Defiance
The new camp, named Camp Defiance, was established December 17. Camp Defiance was located on the south side of Mine Creek and just barely inside the Kansas
border.
</item 87>

<item 88>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 88>

<item 89>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 89>

<item 90>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 90>

<item 91>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 91>

<item 92>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 92>

<item 93>
We Are Acid Mothers Afrirampo!
We Are Acid Mothers Afrirampo! is an album by members of Afrirampo and Acid Mothers Temple, under the band name Acid Mothers Afrirampo.
</item 93>

<item 94>
Kontor Records
Kontor Records is a record label based in Hamburg, Germany. The label's artist roster includes ATB, Tiësto and Scooter. Jens Thele is the head manager of Kontor
and is also the manager of Scooter.
</item 94>

<item 95>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 95>

<item 96>
Statiras Records
Statiras Records is a sub-label of Progressive Records which Progressive founder Gus Statiras launched in the 1980s that recorded jazz musical artists for
release on LP and CD.
</item 96>

<item 97>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 97>

<item 98>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 98>

<item 99>
Black Cobain
Black Cobain attended Virginia State University, graduated magna cum laude, and obtained employment at the Boys & Girls Club, uncertain he could make a viable
living and income from his ambitions as an emcee. During this time, he linked with long-time friend and mentor, Le'Greg O. Harrison, and under his direction
began to professionalize his sound and actively exploit his talent through local performances, collaborations, sets, and freestyles. In 2009, Black signed to
The Board Administration as their first official signee and shortly thereafter left full-time employment to fully pursue emceeing as a career.
</item 99>

<item 100>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 100>
=== END ITEM id=be45cb0b3b4af407 ===
