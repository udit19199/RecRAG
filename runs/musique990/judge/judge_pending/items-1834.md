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

=== ITEM id=2470ba5c33564ed1 ===
Gold sentences and facts:
Sentence 0: "Cold Turkey" is a song written by John Lennon, released as a single in 1969 by the Plastic Ono Band on Apple Records, catalogue Apples 1001 in the United Kingdom, Apple 1813 in the United States. It is the second solo single issued by Lennon, and it peaked at number 30 on the "Billboard" Hot 100 and number 14 on the UK Singles Chart. The song's first appearance on an album was "Live Peace in Toronto 1969" where the song had been performed live on 13 September 1969 with Lennon reading the lyrics off a clip-board.
  Fact 0.0: 'Cold Turkey' is a song written by John Lennon.
  Fact 0.1: 'Cold Turkey' was released as a single in 1969 by the Plastic Ono Band on Apple Records.
  Fact 0.2: 'Cold Turkey' had catalogue Apples 1001 in the United Kingdom.
  Fact 0.3: 'Cold Turkey' had catalogue Apple 1813 in the United States.
  Fact 0.4: 'Cold Turkey' is the second solo single issued by Lennon.
  Fact 0.5: 'Cold Turkey' peaked at number 30 on the Billboard Hot 100.
  Fact 0.6: 'Cold Turkey' peaked at number 14 on the UK Singles Chart.
  Fact 0.7: The first album appearance of 'Cold Turkey' was 'Live Peace in Toronto 1969'.
  Fact 0.8: 'Cold Turkey' was performed live on 13 September 1969 for 'Live Peace in Toronto 1969'.
  Fact 0.9: Lennon read the lyrics of 'Cold Turkey' off a clip-board during the live performance.
Sentence 1: Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles, both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
  Fact 1.0: Apple Records is a record label founded by the Beatles in 1968.
  Fact 1.1: Apple Records is a division of Apple Corps Ltd.
  Fact 1.2: Apple Records was initially intended as a creative outlet for the Beatles, both as a group and individually.
  Fact 1.3: Apple Records was initially intended as a creative outlet for a selection of other artists including Mary Hopkin, James Taylor, Badfinger and Billy Preston.
  Fact 1.4: In practice, the Apple Records roster had become dominated by the mid-1970s by releases of the former Beatles as solo artists.
  Fact 1.5: Allen Klein managed Apple Records from 1969 to 1973.
  Fact 1.6: After 1973, Apple Records was managed by Neil Aspinall on behalf of the Beatles and their heirs.
  Fact 1.7: Neil Aspinall retired in 2007.
  Fact 1.8: Jeff Jones replaced Neil Aspinall in 2007.

Retrieved items:
<item 1>
Con-Test
MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a
near-absence of promotion for both records.
</item 1>

<item 2>
Groovy Decay
In 2007, Yep Roc Records remastered "Groovy Decay" and made it available exclusively as a digital download on its website. The download includes the bonus
tracks, "How Do You Work this Thing?", "It Was the Night", and "Falling Leaves", as well as demo versions of four of the album's tracks as previously issued on
"Groovy Decoy". The demo of "Midnight Fish" is the only "Groovy Decoy" track not included on this re-issue.
</item 2>

<item 3>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 3>

<item 4>
The Anatomy of Addiction
The Anatomy of Addiction is the second and final studio album by the experimental rock band God, released on 5 May 1994 by Big Cat Records.
</item 4>

<item 5>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 5>

<item 6>
Never Too Loud
Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning
record producer Nick Raskulinecz.
</item 6>

<item 7>
Look What I Almost Stepped In...
Look What I Almost Stepped In... is the eighth studio album by the southern California punk rock band The Vandals, released in 2000 by Nitro Records. It was the
band's final album for Nitro, as they moved to their own label Kung Fu Records the following year. Between June and August 2001, the group performed on the
Warped Tour. Much of the album is characterized by the pop-punk music and humorous lyrics for which the band is known.
</item 7>

<item 8>
Small Factory
Small Factory was an American indie rock band formed in 1991 and based in Providence, R.I.. The group was well regarded as an exemplar of 1990s indie rock
although they never achieved great success or influence. The band broke up in 1995, and Dave Auchenbach formed Flora Street, while the other two members
continued working together as The Godrays. Phoebe Summersquash later voiced a character on the TV series Downtown, and in 2005 appeared in Sarah Silverman's
film "Jesus Is Magic." Alex Kemp moved to Chicago and formed the band Assassins with Joe Cassidy, Aaron Miller, Merritt Lear and David Golitko. After signing
with the major label Arista, the album was subsequently never released as the label's president L.A. Reid was fired and the holding company, BMG, briefly closed
the company.
</item 8>

<item 9>
Xanax 25
Xanax 25 is an American alternative rock group that formed in New York, NY in 1991. The band was originally named Sleeper, but was renamed due to trademark
issues that arose. The band most often explained that they took the name after the brother to King Gelimer - "Zano". Xanax 25 found only modest success in their
home country, but were significantly more successful in the Moldavian republic. The band disbanded in 1997 under somewhat mysterious circumstances.
</item 9>

<item 10>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 10>

<item 11>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 11>

<item 12>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 12>

<item 13>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 13>

<item 14>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 14>

<item 15>
Statiras Records
Statiras Records is a sub-label of Progressive Records which Progressive founder Gus Statiras launched in the 1980s that recorded jazz musical artists for
release on LP and CD.
</item 15>

<item 16>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 16>

<item 17>
Strange Little Girl
"Strange Little Girl" by the Stranglers was released in the UK in 1982 as their last single while signed to Liberty Records (part of EMI). By the time of
release, the band had already decided to leave the label for Epic Records, and this last single was part of the severance deal, along with the compilation
album, "The Collection 1977-1982".
</item 17>

<item 18>
Blank Unstaring Heirs of Doom
Blank Unstaring Heirs of Doom is a "best of" recording by Jana Hunter in 2005. It is the first release on Devendra Banhart's Gnomonsong record label. The album
was recorded on two- and four-track recorders, and computers. Most of the recording was done by Jana herself in Texas.
</item 18>

<item 19>
Sky Saxon
In 2008, Saxon and the Seeds collaborated on some new songs and recordings with Billy Corgan of the Smashing Pumpkins. Saxon later appeared in the music video
of the Smashing Pumpkins' song "Superchrist". Sky Saxon's last performance and recording was done in Austin, Texas.
</item 19>

<item 20>
YouTube
In May 2014, prior to the launch of YouTube's subscription-based Music Key service, the independent music trade organization Worldwide Independent Network
alleged that YouTube was using non-negotiable contracts with independent labels that were "undervalued" in comparison to other streaming services, and that
YouTube would block all music content from labels who do not reach a deal to be included on the paid service. In a statement to the Financial Times in June
2014, Robert Kyncl confirmed that YouTube would block the content of labels who do not negotiate deals to be included in the paid service "to ensure that all
content on the platform is governed by its new contractual terms." Stating that 90% of labels had reached deals, he went on to say that "while we wish that we
had [a] 100% success rate, we understand that is not likely an achievable goal and therefore it is our responsibility to our users and the industry to launch
the enhanced music experience." The Financial Times later reported that YouTube had reached an aggregate deal with Merlin Network—a trade group representing
over 20,000 independent labels, for their inclusion in the service. However, YouTube itself has not confirmed the deal.
</item 20>

<item 21>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 21>

<item 22>
Salt Song
Salt Song is an album by jazz saxophonist Stanley Turrentine recorded for the CTI Note label featuring performances by Turrentine with an orchestra arranged by
Eumir Deodato. The CD rerelease added another track.
</item 22>

<item 23>
Horse with a Heart
Horse with a Heart is the first studio album by Altan, released in May 1989 on the Green Linnet Records label.
</item 23>

<item 24>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 24>

<item 25>
CKRD-FM
Owned by Touch Canada Broadcasting (2006) Inc. (the general partner) and 1188011 Alberta Ltd. and Touch Canada Broadcasting Inc. (the limited partners),
carrying on business as Touch Canada Broadcasting Limited Partnership, the station received Canadian Radio-television and Telecommunications Commission on
December 8, 2009.
</item 25>

<item 26>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 26>

<item 27>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 27>

<item 28>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 28>

<item 29>
Post-punk
During the initial punk era, a variety of entrepreneurs interested in local punk-influenced music scenes began founding independent record labels, including
Rough Trade (founded by record shop owner Geoff Travis) and Factory (founded by Manchester-based television personality Tony Wilson). By 1977, groups began
pointedly pursuing methods of releasing music independently , an idea disseminated in particular by the Buzzcocks' release of their Spiral Scratch EP on their
own label as well as the self-released 1977 singles of Desperate Bicycles. These DIY imperatives would help form the production and distribution infrastructure
of post-punk and the indie music scene that later blossomed in the mid-1980s.
</item 29>

<item 30>
Big Blue Note
"Big Blue Note" is a song co-written and recorded by American country music artist Toby Keith. It was released in September 2005 as the third and final single
from Keith's album "Honkytonk University". It peaked at number 5 on the United States country charts. Partway through the single's release, DreamWorks Records
closed its country division, so Keith promoted the album via his own label, Show Dog Nashville. Keith wrote the song with Scotty Emerick.
</item 30>

<item 31>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 31>

<item 32>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 32>

<item 33>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 33>

<item 34>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 34>

<item 35>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 35>

<item 36>
Beyond Warped Live Music Series
Beyond Warped Live Music Series is a Dualdisc DVD/CD by the Huntington Beach, California punk rock band Guttermouth, released in 2005 by Immergent Records. The
DVD side of the disc contains a 9-song live performance by the band on the 2004 Warped Tour, filmed in high definition and mixed in 5.1 Dolby surround sound. It
also contains audio tracks of the studio album versions of each song from the setlist. The CD side of the disc contains the studio album versions of all 9 songs
from the setlist. Some of the songs are mistitled on the album sleeve and DVD menus.
</item 36>

<item 37>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 37>

<item 38>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 38>

<item 39>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 39>

<item 40>
Sonic Youth Recordings
Sonic Youth Recordings (sometimes referred to as SYR) is a record label established by American alternative rock band Sonic Youth in 1996. SYR was set up to
allow the band to release records by themselves and their friends without the commercial pressures of a major label. As a result, the work on this label tends
towards free improvisation and experimental music.
</item 40>

<item 41>
Cool It Now
With the group now signed to MCA Records, "Cool It Now" (and the album from which it came) was given more extensive and widespread promotion than any single
from their previous album (which had been released through a smaller, independent label), and helped bring the group a bigger fan base. The song was the group's
first top 10 pop single, peaking at number four on the pop chart, and their second number one R&B hit.
</item 41>

<item 42>
Cold Turkey
"Cold Turkey" is a song written by John Lennon, released as a single in 1969 by the Plastic Ono Band on Apple Records, catalogue Apples 1001 in the United
Kingdom, Apple 1813 in the United States. It is the second solo single issued by Lennon, and it peaked at number 30 on the "Billboard" Hot 100 and number 14 on
the UK Singles Chart. The song's first appearance on an album was "Live Peace in Toronto 1969" where the song had been performed live on 13 September 1969 with
Lennon reading the lyrics off a clip-board.
</item 42>

<item 43>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 43>

<item 44>
Alt.music.hardcore
Alt.music.hardcore is the tenth studio LP by punk band 7 Seconds. It is composed of the 1982 Skins, Brains, and Guts 7" EP (1-9), the 1983 Committed for Life 7"
EP (10-16), and the 1985 Blast From the Past EP (17-18)
</item 44>

<item 45>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 45>

<item 46>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 46>

<item 47>
Hawk Nelson
Dunn's departure from the band, with Steingard replacing him on vocals marked the shift in the band's genre from fast-paced pop punk to a softer, contemporary
alternative pop rock. On December 11, 2012, Hawk Nelson announced they had signed with Fair Trade Services. "Made" was released on April 2, 2013. The album's
release was preceded by the release of the album's debut single on January 15, 2013, "Words", featuring Bart Millard of MercyMe, which reached No. 1 on the
Christian Hot AC/CHR charts.
</item 47>

<item 48>
The Horse That Bud Bought
The Horse That Bud Bought is the fourth studio album from heavy metal band Galactic Cowboys. The album title comes from the lyrics to the song "Oregon". The
song is derived from real life events where bassist Monty Colvin and his family (mother and father) sold all of their worldly goods and joined a cult that lived
in a commune up in the mountains of Oregon. The cult leader was upset that Monty's father had bought him a horse and told him he had to give it to the whole
"family".
</item 48>

<item 49>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 49>

<item 50>
Trojica u mraku
Trojica u mraku is the fifth album of the Croatian rock band Aerodrom, released through Jugoton in 1986. The album was named after the comic book written by
Andrija Maurović and introduces band's frontman Jurica Pađen as a producer. The band records as a trio, with Zlatan Živković returning, this time on drums.
"Trojica u mraku" doesn't bring any successful single and the band broke up several months after the album was released. It was their last album until the
reunion in 2000.
</item 50>

<item 51>
Wild Thing (Tone Lōc song)
``Wild Thing ''Single by Tone Lōc from the album Lōc - ed After Dark Released January 1989 Recorded Genre Rap rock Length 4: 23 Label Delicious Vinyl Songwriter
(s) Anthony Terrell Smith, Matt Dike, Marvin Young Producer (s) Matt Dike, Michael Ross Tone Lōc singles chronology`` Wild Thing'' (1989) ``Funky Cold Medina
''(1989)`` Wild Thing'' (1989) ``Funky Cold Medina ''(1989)
</item 51>

<item 52>
Al Bell
Al Bell (born Alvertis Isbell, March 15, 1940) is an American record producer, songwriter, and record executive. He is best known as having been an executive
and co-owner of Stax Records, based in Memphis, Tennessee, during the latter half of the label's 19-year existence.
</item 52>

<item 53>
That's All There Is
That's All There Is a punk rock album by Eerie Von. Von wrote, performed, recorded and produced the album by himself. It was released in 2006 by the label
Ghastly Records. "That's All There Is" was Von's fourth album since he left the metal band Danzig. The album was recorded in Eerie Von's home studio and marked
a diversion from the gothic rock of his previous solo albums. It is the only album to be released under the Spidercider project.
</item 53>

<item 54>
Parental Advisory
The Parental Advisory label (abbreviated PAL) is a warning label first introduced by the Recording Industry Association of America (RIAA) in 1985 and later
adopted by the British Phonographic Industry (BPI) in 2011. It is placed on audio recordings in recognition of excessive profanities or inappropriate
references, with the intention of alerting parents of potentially unsuitable material for younger children. The label was first affixed on physical 33 1 / 3 rpm
records, compact discs and cassette tapes, and it has been included on digital listings offered by online music stores to accommodate the growing popularity of
the latter platform.
</item 54>

<item 55>
King Kobra III
King Kobra III, released in 1988 on New Renaissance Records, was the first and last album by the Edwards, Michael-Phillips, Northrup, Hart and Appice line-up of
King Kobra. After the demise of the original line-up, remaining members Carmine Appice and David Michael-Phillips teamed up with Johnny Edwards, Jeff Northrup
and Larry Hart, all 3 members of the Sacramento, CA band Northrup at the time.
</item 55>

<item 56>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 56>

<item 57>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 57>

<item 58>
Ornament Records
Ornament Records is a German record label set up in 1972 by Siegfried A. "Ziggy" Christmann. It initially specialised in issuing live recordings of blues
artists who were touring Germany. Soon the label started releasing jazz and German (especially Moselle Franconian) folk music as well.
</item 58>

<item 59>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 59>

<item 60>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 60>

<item 61>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 61>

<item 62>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 62>

<item 63>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 63>

<item 64>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 64>

<item 65>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 65>

<item 66>
Sleep Is the Enemy
Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones. The album was released on February 17, 2006 in Europe and February 21 in Canada.
The album was released in the US on May 23. "She's Drugs" was featured in the Swedish vampire film "Frostbiten". "Baby Hates Me" served as the theme song for
WWE Backlash.
</item 66>

<item 67>
Doesn't Play Well with Others
Doesn't Play Well with Others is the second full-length solo album by Lagwagon and Bad Astronaut frontman Joey Cape, released on June 1, 2011. It was released
with one song at a time, each month, during 2010 on Joey Cape's official website, beginning on January 18, 2010.
</item 67>

<item 68>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 68>

<item 69>
Biltmore Records
Biltmore Records was a United States based record label active from 1949 through 1951. The label was headquartered in New York City. Biltmore Records were often
reissues of recordings no longer in the catalogues of other labels. When RCA Victor found out that Biltmore were making unauthorized reissues of material
originally recorded by Victor, they sued Biltmore, putting Biltmore out of business.
</item 69>

<item 70>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 70>

<item 71>
Turkey Time (play)
Turkey Time is a farce by Ben Travers. It was one of the series of Aldwych farces that ran nearly continuously at the Aldwych Theatre in London from 1923 to
1933. The story concerns two guests, staying at the Stoatt household for Christmas, who offer shelter to a pretty concert performer left stranded when her
employer absconds, leaving his cast unpaid.
</item 71>

<item 72>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 72>

<item 73>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 73>

<item 74>
Wolverine Blues
Wolverine Blues is the third studio album by Swedish death metal band Entombed, released on October 4, 1993 by Earache Records. The album displays a completely
different sound from previous releases, combining elements of hard rock, heavy metal, and hardcore punk while still retaining much of their traditional, death
metal roots, in a style that would later be known as death 'n' roll. The band also adopted a mid-tempo groove metal style for this release, similar to that of
American heavy metal band Pantera.
</item 74>

<item 75>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 75>

<item 76>
Chemical Heart
"Chemical Heart" was the first single released from Grinspoon's third studio album "New Detention" in 2002. It was a surprising change for fans because the
grunge rock band had released ballads before, but they had never released one as their first single, and most people were expecting a hard rocking song like the
later released single "Lost Control". The single marked a change in the band that could be seen after the year-long break they took from touring and recording,
this time working with the record label Sony Universal, a joint venture with Sony BMG and Universal Music Group, instead of their low-key indie label Grudge
Records.
</item 76>

<item 77>
Kanye West
On January 5, 2012, West announced his establishment of the creative content company DONDA, named after his late mother Donda West. In his announcement, West
proclaimed that the company would "pick up where Steve Jobs left off"; DONDA would operate as "a design company which will galvanize amazing thinkers in a
creative space to bounce their dreams and ideas" with the "goal to make products and experiences that people want and can afford." West is notoriously secretive
about the company's operations, maintaining neither an official website nor a social media presence. In stating DONDA's creative philosophy, West articulated
the need to "put creatives in a room together with like minds" in order to "simplify and aesthetically improve everything we see, taste, touch, and feel.".
Contemporary critics have noted the consistent minimalistic aesthetic exhibited throughout DONDA creative projects.
</item 77>

<item 78>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 78>

<item 79>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 79>

<item 80>
Dream Walkin'
Dream Walkin' is the fourth studio album from American country music artist Toby Keith. His last studio album for Mercury Records before signing with Dreamworks
Records, it was certified gold by the RIAA for sales of 500,000 copies. The tracks "We Were in Love", "I'm So Happy I Can't Stop Crying", "Dream Walkin'", and
"Double Wide Paradise" were all released as singles. Respectively, these reached #2, #2, #5, and #40 on the Hot Country Songs charts, making this the first
studio album of Keith's career not to produce any Number One hits.
</item 80>

<item 81>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 81>

<item 82>
Life, Love & Hope
Life, Love & Hope is the sixth studio album by American rock band Boston. It was released on December 3, 2013 by Frontiers Records, making it their first studio
album in eleven years. It is the first album released following the death of Brad Delp. Delp recorded vocals on the songs "Didn't Mean to Fall in Love", "Sail
Away", "Someone", and "Te Quiero Mia", the last of which being a re-arrangement of "I Had a Good Time", from "Corporate America".
</item 82>

<item 83>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 83>

<item 84>
Arctic Moon
Arctic Moon later became synonymous with labels such as Armada Music and Aly & Fila’s Future Sound of Egypt Recordings internet radio show. He released singles
"True Romance" and "Adelaide" on the latter label. The tracks peaked on download charts and gained large support from other DJs.
</item 84>

<item 85>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 85>

<item 86>
More Protein
More Protein is a record label started by Boy George and Jeremy Healy in 1989. It was created after finding a label to release the Jeremy Healy produced E-Zee
Possee song Everything Starts With an 'E', which attained notoriety through its explicit discussion of drugs, proved impossible.
</item 86>

<item 87>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 87>

<item 88>
Burn It Black
Burn It Black is the first full-length studio album of the American rock band Injected. It was produced by Butch Walker and released on February 26, 2002 on
Island Records.
</item 88>

<item 89>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 89>

<item 90>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 90>

<item 91>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 91>

<item 92>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 92>

<item 93>
Meteor Records
The label was not a success and by 1956 it was clear that the growing teenage rock 'n roll market was not buying Southern based blues. In 1957 Meteor Records
issued its last recording and the Bihari brothers consolidated their labels in Los Angeles. The last issue by Meteor was in late 1957. Although the label did
not succeed economically, it was an innovative effort on the part of the Bihari brothers to broaden the musical base.
</item 93>

<item 94>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 94>

<item 95>
Bone Thugs-n-Harmony
Due to conflicts within the group, longtime members Krayzie Bone and Wish Bone officially left the group in April 2011 to work with their independent label, The
Life Entertainment. They would later return, officially re-unifying the group. In August 2013, however, Layzie Bone announced that he would be stepping aside to
work more on his solo career. In the same month, BTNH signed with eOne Entertainment (formerly known as Koch Records), who they had previously partnered with to
release 2006's Thug Stories. Layzie Bone has since re-united with the group. On April 28th the entire group performed a show in Biloxi, MS along with Juvenile &
Nelly. On June 1st of 2018, Bone Thugs will be reuniting for a show just outside Boston, Massachusetts, at the Wonderland Ballroom in Revere, MA.
</item 95>

<item 96>
Crazy Love (Hawk Nelson album)
Crazy Love is the fifth studio album from Canadian Christian rock band Hawk Nelson. It was released on February 8, 2011. It is the last album with lead vocalist
Jason Dunn, who left the band in 2012 to pursue a solo career. The album netted a nomination for Best Contemporary Christian/Gospel Album at the Juno Awards of
2012.
</item 96>

<item 97>
Home (6cyclemind album)
Home is the third album of the Filipino band, 6cyclemind. Having 10 cover tracks and only one original song, it was released by Sony BMG Philippines Inc. in
2007.
</item 97>

<item 98>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 98>

<item 99>
Kontor Records
Kontor Records is a record label based in Hamburg, Germany. The label's artist roster includes ATB, Tiësto and Scooter. Jens Thele is the head manager of Kontor
and is also the manager of Scooter.
</item 99>

<item 100>
Old Ways
Old Ways is the 14th studio album by Canadian musician and singer-songwriter Neil Young, released on August 12, 1985 on Geffen Records.
</item 100>
=== END ITEM id=2470ba5c33564ed1 ===

=== ITEM id=57c2121b9ced6cd6 ===
Gold sentences and facts:
Sentence 0: Missing in Action is a 1984 American action film directed by Joseph Zito and starring Chuck Norris. It is set in the context of the Vietnam War POW/MIA issue. Colonel Braddock, who escaped a Vietnamese prisoner of war camp 10 years earlier, returns to Vietnam to find American soldiers listed as missing in action during the Vietnam War. The film was followed by a prequel, "" (1985), and a sequel, "" (1988).
  Fact 0.0: Missing in Action is a 1984 American action film.
  Fact 0.1: Missing in Action was directed by Joseph Zito.
  Fact 0.2: Missing in Action stars Chuck Norris.
  Fact 0.3: Missing in Action is set in the context of the Vietnam War POW/MIA issue.
  Fact 0.4: Colonel Braddock escaped a Vietnamese prisoner of war camp 10 years earlier.
  Fact 0.5: Colonel Braddock returns to Vietnam to find American soldiers listed as missing in action during the Vietnam War.
  Fact 0.6: Missing in Action was followed by a prequel released in 1985.
  Fact 0.7: Missing in Action was followed by a sequel released in 1988.
Sentence 1: Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
  Fact 1.0: Chuck Norris played Cordell Walker, a Texas Ranger, in the main cast.
  Fact 1.1: Clarence Gilyard played James Trivette, a Texas Ranger, in the main cast.
  Fact 1.2: Sheree J. Wilson played Alexandra Cahill, an Assistant District Attorney, in the main cast.
  Fact 1.3: Gailard Sartain played CD Parker, a former Texas Ranger and bar owner, in the main cast.
  Fact 1.4: Noble Willingham is listed as a main cast member.
  Fact 1.5: Floyd Westerman, as Apesanahkwat, played Raymond Firewalker, Walker's uncle, in the main cast.
  Fact 1.6: Jimmy Wlcek played Trent Malloy, a karate instructor and private detective, listed as a guest role.
  Fact 1.7: Marco Sanchez played Carlos Sandoval, a police detective, in a recurring role.
  Fact 1.8: Judson Mills played Francis Gage, a Texas Ranger, in the main cast.
  Fact 1.9: Nia Peeples played Sydney Cooke, a Texas Ranger, in the main cast.

Retrieved items:
<item 1>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 1>

<item 2>
Paul Walker
Paul William Walker IV (September 12, 1973 -- November 30, 2013) was an American actor best known for his role as Brian O'Conner in The Fast and Furious
franchise. Walker first gained prominence in 1999 with roles in the teen films She's All That and Varsity Blues. In 2001, he gained international fame for his
performance in the street racing action film The Fast and the Furious (2001), a role he reprised in five of the next six installments, but died in 2013 in the
middle of filming Furious 7 (2015).
</item 2>

<item 3>
Colt Walker
The 1847 Colt Walker was the largest and most powerful black powder repeating handgun ever made. It was created in the mid-1840s in a collaboration between
Texas Ranger Captain Samuel Hamilton Walker (1817 -- 47) and American firearms inventor Samuel Colt (1814 -- 62), building upon the earlier Colt Paterson
design. Walker wanted a handgun that was extremely powerful at close range.
</item 3>

<item 4>
Wayne Dehart
Wayne Dehart is an American actor of film and television who has been onscreen since the 1980s. He has appeared in such films as "RoboCop 2", "A Perfect World"
and "Looper" and such television programs as "Walker, Texas Ranger", "Prison Break" and "Breaking Bad" (episode "Blood Money").
</item 4>

<item 5>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 5>

<item 6>
Missing in Action (film)
Missing in Action is a 1984 American action film directed by Joseph Zito and starring Chuck Norris. It is set in the context of the Vietnam War POW/MIA issue.
Colonel Braddock, who escaped a Vietnamese prisoner of war camp 10 years earlier, returns to Vietnam to find American soldiers listed as missing in action
during the Vietnam War. The film was followed by a prequel, "" (1985), and a sequel, "" (1988).
</item 6>

<item 7>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 7>

<item 8>
Jay Silverheels
Jay Silverheels achieved his greatest fame as Tonto on The Lone Ranger. The fictional story line maintains that a small group of Texas Rangers were massacred,
with only a ``lone ''survivor. The Lone Ranger and Tonto then ride throughout the West to assist those challenged by the lawless element. Their expenses and
bullets are provided through a silver mine owned by The Lone Ranger, who also names his horse`` Silver''. Being irreplaceable in his role, Silverheels appeared
in the film sequels: The Lone Ranger (1956) and The Lone Ranger and the Lost City of Gold (1958).
</item 8>

<item 9>
Sheree J. Wilson
Sheree Julienne Wilson (born December 12, 1958) is an American actress, producer, businesswoman, and model. She is best known for her roles as April Stevens
Ewing on the American primetime television series Dallas (1986 -- 1991) and as Alex Cahill - Walker on the television series Walker, Texas Ranger (1993 --
2001).
</item 9>

<item 10>
Lost in Space (film)
William Hurt as Professor John Robinson Mimi Rogers as Professor Maureen Robinson Heather Graham as Dr. Judy Robinson Lacey Chabert as Penny Robinson Jack
Johnson as Will Robinson Matt LeBlanc as Major Don West Gary Oldman as Dr. Zachary Smith / Spider Smith Dick Tufeld as the voice of the Robot Jared Harris as
Older Will Robinson Lennie James as Jeb Walker
</item 10>

<item 11>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 11>

<item 12>
Christopher Masterson
Christopher Kennedy Masterson (born January 22, 1980) is an American actor and disc jockey known best for his role as Francis on Malcolm in the Middle. He is
the younger brother of That '70s Show cast member Danny Masterson, older brother of The Walking Dead cast member Alanna Masterson, and older brother of Last Man
Standing cast member Jordan Masterson.
</item 12>

<item 13>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 13>

<item 14>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 14>

<item 15>
Brandon Walker
Brandon Walker is a fictional character on the NBC soap opera Days of Our Lives. He was played by Matt Cedeño from 1999 to 2003 and again in 2004 and 2005. He
is Nicole and Taylor Walker's half - brother. His mother Fay Walker had an affair with Commander Abe Carver while she was married to Paul Mendez.
</item 15>

<item 16>
Tales of the Texas Rangers
Tales of the Texas Rangers is a 20th century Western old-time radio and television police procedural drama which originally aired on NBC Radio from 1950 to 1952
and later on CBS Television from 1955 to 1958. Film star Joel McCrea voiced the radio version as the fictitious Texas Ranger Jace Pearson, who uses the latest
scientific techniques to identify criminals. His faithful horse, Charcoal (or "Charky"), helps Pearson to track down the culprits. The radio shows, some of
which are available on the Internet, are reenactments of actual Texas Ranger cases.
</item 16>

<item 17>
Dale Horvath
Dale Horvath is a fictional character from the comic book series The Walking Dead and is portrayed by Jeffrey DeMunn in the American television series of the
same name. The character's death in the latter half of the second season of the show marks a significant departure from the comics, where Dale survived much
longer. In both media, he is shown to be the group's primary moral center.
</item 17>

<item 18>
Charlie's Angels
Actor Character Seasons Years 5 Kate Jackson Sabrina Duncan Main 1976 -- 1979 Farrah Fawcett Jill Munroe Main Guest 1976 -- 1977 Jaclyn Smith Kelly Garrett Main
1976 -- 1981 Cheryl Ladd Kris Munroe Main 1977 -- 1981 Shelley Hack Tiffany Welles Main 1979 -- 1980 Tanya Roberts Julie Rogers Main 1980 -- 1981 David Doyle
John Bosley Main 1976 -- 1981 John Forsythe (voice) Charles ``Charlie ''Townsend Main 1976 -- 1981
</item 18>

<item 19>
John "Hannibal" Smith
Colonel John ``Hannibal ''Smith, played by George Peppard, is a fictional character and one of the four protagonists of the 1980s action - adventure television
series The A-Team. The producers originally had James Coburn in mind to play the part of Hannibal, but it eventually ended up going to Peppard.
</item 19>

<item 20>
John Schneider (screen actor)
John Richard Schneider (born April 8, 1960) is an American actor and country music singer. He is best known for his portrayal of Beauregard ``Bo ''Duke in the
American television action / comedy series The Dukes of Hazzard, (opposite Tom Wopat, Catherine Bach and James Best), Jonathan Kent in the 2001 -- 11 TV series
Smallville (an adaptation of Superman), and James`` Jim'' Cryer on the television series The Haves and the Have Nots, created by Tyler Perry.
</item 20>
=== END ITEM id=57c2121b9ced6cd6 ===
