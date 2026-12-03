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

=== ITEM id=dc8c05af44e2ad9b ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded March 19, 1958.
  Fact 0.2: The article gives the age of Warner Bros. Records as 60 years ago (1958-03-19).
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: Warner Bros. Records is self-distributed in the US.
  Fact 0.5: WEA International distributes Warner Bros. Records outside the US.
  Fact 0.6: Rhino Entertainment Company handles re-issues for Warner Bros. Records.
  Fact 0.7: Warner Bros. Records has various genres.
  Fact 0.8: Warner Bros. Records has country of origin United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: The official website of Warner Bros. Records is warnerbrosrecords.com.
Sentence 1: ``Top Gun Anthem ''is an instrumental rock composition and the theme for the 1986 film Top Gun. Harold Faltermeyer wrote the music. Steve Stevens played guitar on the recording. In the film, the full song is heard in the film's ending scene.
  Fact 1.0: Top Gun Anthem is an instrumental rock composition.
  Fact 1.1: Top Gun Anthem is the theme for the 1986 film Top Gun.
  Fact 1.2: Harold Faltermeyer wrote the music for Top Gun Anthem.
  Fact 1.3: Steve Stevens played guitar on the Top Gun Anthem recording.
  Fact 1.4: In the film Top Gun, the full song is heard in the film's ending scene.
Sentence 2: Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
  Fact 2.0: Atomic Playboys is the first studio album by guitarist Steve Stevens.
  Fact 2.1: Atomic Playboys was released in 1989 through Warner Bros. Records.
  Fact 2.2: A remastered edition of Atomic Playboys containing two bonus tracks was reissued on August 5, 2013 through Rock Candy Records.
  Fact 2.3: The Atomic Playboys album reached No. 119 on the U.S. Billboard 200 chart.
  Fact 2.4: The cover art of Atomic Playboys was done by surrealist artist H.R. Giger.
  Fact 2.5: H.R. Giger designed the Xenomorph creature in the Alien film series.

Retrieved items:
<item 1>
The Horse That Bud Bought
The Horse That Bud Bought is the fourth studio album from heavy metal band Galactic Cowboys. The album title comes from the lyrics to the song "Oregon". The
song is derived from real life events where bassist Monty Colvin and his family (mother and father) sold all of their worldly goods and joined a cult that lived
in a commune up in the mountains of Oregon. The cult leader was upset that Monty's father had bought him a horse and told him he had to give it to the whole
"family".
</item 1>

<item 2>
Dad's Army
The show's theme tune, ``Who do you think you are kidding, Mr Hitler? ''was Jimmy Perry's idea, intended as a gentle pastiche of wartime songs. It was the only
pastiche in the series, as the other music used was contemporary to the 1940s. Perry wrote the lyrics himself and composed the music with Derek Taverner. Perry
persuaded one of his childhood idols, wartime entertainer Bud Flanagan, to sing the theme for 100 guineas. Flanagan died less than a year after the recording.
At the time it was widely believed to be a wartime song.
</item 2>

<item 3>
Everything That Glitters (Is Not Gold)
"Everything That Glitters (Is Not Gold)" is a song co-written and recorded by American country music artist Dan Seals. It was released in March 1986 as the
third single from the album "Won't Be Blue Anymore". It peaked at number-one in both the United States and Canada. The song was written by Seals and Bob McDill.
</item 3>

<item 4>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 4>

<item 5>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 5>

<item 6>
Volume 10 (rapper)
Volume 10's debut solo single ``Pistolgrip - Pump ''was released in 1993 to critical acclaim despite being edited for radio and referred to simply as`` Pump''
in 1994. The single was later recorded by Rage Against The Machine for their album Renegades.
</item 6>

<item 7>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 7>

<item 8>
August Rush
Except for ``Dueling Guitars '', all of August's guitar pieces were played by American guitarist - composer Kaki King. King's hands are used in close - ups for
August Rush.
</item 8>

<item 9>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 9>

<item 10>
Top Gun Anthem
``Top Gun Anthem ''is an instrumental rock composition and the theme for the 1986 film Top Gun. Harold Faltermeyer wrote the music. Steve Stevens played guitar
on the recording. In the film, the full song is heard in the film's ending scene.
</item 10>

<item 11>
Blues for We
Blues for We is the third album by American blues guitarist Mel Brown (guitarist) recorded in 1969 for the Impulse! label.
</item 11>

<item 12>
Terry Nelson (musician)
Terry Nelson Skinner (born August 24, 1947) was an American disc jockey from Russellville, Alabama, United States. Together with a group of studio musicians,
Nelson released a single in 1971 under the name C. Company featuring Terry Nelson. The single, entitled "Battle Hymn of Lt. Calley", was a spoken-word recording
with a musical background which defended William Calley and the incident at My Lai, for which Calley was court-martialed in 1970-71. Originally issued on a
small local label, Quickit Records, it was reissued nationally on Plantation Records in April 1971. The single reached No. 37 on the "Billboard" Hot 100 charts
and No. 49 on Hot Country Songs.
</item 12>

<item 13>
Music Is My Life
Music Is My Life is the seventh studio album by Billy Preston, released in 1972. The album contains Preston's first number 1 single, "Will It Go Round in
Circles", and a cover of the Beatles' song "Blackbird". It is also the first of his albums to feature his future A&M Records label-mates the Brothers Johnson.
Another track, "God Loves You", was issued on a single as the B-side of "Slaughter", Preston's theme song for the 1972 film of the same name.
</item 13>

<item 14>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 14>

<item 15>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 15>

<item 16>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 16>

<item 17>
GeminiJets
GeminiJets is a diecast model airplane manufacturer based in Las Vegas, Nevada, United States founded in 1998 under the name of SkyJets. The product line is
named GeminiJets, but ADI (Airliners Distributing Inc.) is the founding company holding the production licenses from airlines and aircraft manufacturers,
including but not limited to Boeing, Airbus, McDonnell Douglas, and Embraer. ADI makes and markets aircraft in several different scales.
</item 17>

<item 18>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 18>

<item 19>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 19>

<item 20>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 20>

<item 21>
Hawk Nelson
Dunn's departure from the band, with Steingard replacing him on vocals marked the shift in the band's genre from fast-paced pop punk to a softer, contemporary
alternative pop rock. On December 11, 2012, Hawk Nelson announced they had signed with Fair Trade Services. "Made" was released on April 2, 2013. The album's
release was preceded by the release of the album's debut single on January 15, 2013, "Words", featuring Bart Millard of MercyMe, which reached No. 1 on the
Christian Hot AC/CHR charts.
</item 21>

<item 22>
Gameface
Gameface is the debut studio album by Filipino pop/R&B singer Jay R, released in the Philippines in August 2003 by Universal Records. He produced the album
together with Ray Brown and Troy Johnson, in partnership with NuLife and his record label. To date, the album has reached Platinum status by the Philippine
Association of the Record Industry (PARI), denoting over 30,000 units sold in the country.
</item 22>

<item 23>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 23>

<item 24>
A Fistful of Alice
A Fistful of Alice is a live album by Alice Cooper. It was released in 1997, and was recorded the previous year at Sammy Hagar's Cabo Wabo club in Cabo San
Lucas, Mexico. Slash plays guitar for part of the album (returning the favor after Cooper guested on "The Garden from the 1991 Guns N' Roses album "Use Your
Illusion I") and Cooper says before the song "Desperado" that it was written about Jim Morrison, who died in 1971, the same year Cooper wrote the song. Also
featured in the album are Rob Zombie on vocals and Sammy Hagar on guitar. The only song from the show that has not been commercially released is the title track
from 1991's "Hey Stoopid". The last song, "Is Anyone Home?", is a studio recording recorded specifically for the album.
</item 24>

<item 25>
Soundsigns
Soundsigns is an album by the American jazz saxophonist Dewey Redman of performances recorded in 1978 for the Galaxy label.
</item 25>

<item 26>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 26>

<item 27>
Back to the Future (soundtrack)
``The Washington Post ''- Composed by John Philip Sousa`` Mr. Sandman'' - Performed by The Four Aces ``The Ballad of Davy Crockett ''- Performed by Fess
Parker`` Pledging My Love'' - Performed by Johnny Ace ``Out the Window ''- Performed by Edward Van Halen
</item 27>

<item 28>
Theme from The Greatest American Hero (Believe It or Not)
``Believe It or Not ''is a song composed by Mike Post (music) and Stephen Geyer (lyrics) and sung by American singer Joey Scarbury. It serves as the theme song
for the television series The Greatest American Hero. The track was later included on Scarbury's 1981 debut album America's Greatest Hero.
</item 28>

<item 29>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 29>

<item 30>
In the Heat of the Night (TV series)
The theme song, ``In the Heat of the Night, ''was recorded by Quincy Jones, and is usually paired with`` They Call Me Mr. Tibbs'' on albums. Bill Champlin of
the band Chicago sang the opening theme song for the television series.
</item 30>

<item 31>
Trigger Happy!
Trigger Happy! is the sole album led by American jazz double bassist Trigger Alpert which was recorded in 1956 for the Riverside label. The album was also
issued under Zoot Sims Al Cohn and Tony Scott's names as East Coast Sounds.
</item 31>

<item 32>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 32>

<item 33>
The Joey Heatherton Album
The Joey Heatherton Album is a 1972 album by Joey Heatherton. Her cover of the 1957 Ferlin Husky song "Gone" became a minor hit, but the album didn't do
particularly well. Tony Scotti and Tommy Oliver produced and arranged it. It was mixed by Michael Lloyd.
</item 33>

<item 34>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 34>

<item 35>
Post-punk
During the initial punk era, a variety of entrepreneurs interested in local punk-influenced music scenes began founding independent record labels, including
Rough Trade (founded by record shop owner Geoff Travis) and Factory (founded by Manchester-based television personality Tony Wilson). By 1977, groups began
pointedly pursuing methods of releasing music independently , an idea disseminated in particular by the Buzzcocks' release of their Spiral Scratch EP on their
own label as well as the self-released 1977 singles of Desperate Bicycles. These DIY imperatives would help form the production and distribution infrastructure
of post-punk and the indie music scene that later blossomed in the mid-1980s.
</item 35>

<item 36>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 36>

<item 37>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 37>

<item 38>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 38>

<item 39>
Tears of the Sun
Willis produced "Tears of the Sun" through Cheyenne Enterprises, his production company, and took the title from an early sub–title for "Live Free or Die Hard",
the fourth film in the "Die Hard" series. He filmed the sequel on the condition that he could use its sub-title for his SEALs war film. The cast of "Tears of
the Sun" includes actual African refugees living in the United States.
</item 39>

<item 40>
Steven Adler
Steven Adler (born Michael Coletti; January 22, 1965) is an American musician. He is best known as the former drummer and co-songwriter of the hard rock band
Guns N' Roses, with whom he achieved worldwide success in the late 1980s. Adler was fired from Guns N' Roses over his heroin addiction in 1990, following which
he reformed his old band Road Crew and briefly joined BulletBoys, which both proved unsuccessful. During the 2000s, Adler was the drummer of the band Adler's
Appetite, and from 2012, he had held the same position in the band Adler. In early 2017, he declared that he has no intention to continue with the band and that
the band has now dissolved, with the reason being his lack of interest in performing during poorly attended concerts. He appeared on the second and fifth
seasons of the reality TV show "Celebrity Rehab with Dr. Drew", as well as on the first season of its spin-off "Sober House". He was inducted into the Rock and
Roll Hall of Fame in 2012 as a member of Guns N' Roses.
</item 40>

<item 41>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 41>

<item 42>
Kingpin (Tinsley Ellis album)
Kingpin is a 2000 blues album by Tinsley Ellis. It was recorded at Ocean Way by David Z (also the producer) who also mixed at Javelina Recording Studio (both in
Nashville, Tennessee) for Supersonic Productions. It was mastered by George Marino at Sterling Sound New York. Tinsley wrote/co-wrote three of the songs.
</item 42>

<item 43>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 43>

<item 44>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 44>

<item 45>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 45>

<item 46>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 46>

<item 47>
Meteor Records
The label was not a success and by 1956 it was clear that the growing teenage rock 'n roll market was not buying Southern based blues. In 1957 Meteor Records
issued its last recording and the Bihari brothers consolidated their labels in Los Angeles. The last issue by Meteor was in late 1957. Although the label did
not succeed economically, it was an innovative effort on the part of the Bihari brothers to broaden the musical base.
</item 47>

<item 48>
Trust No One (Dave Navarro album)
Trust No One is the debut solo album by Jane's Addiction and former Red Hot Chili Peppers guitarist Dave Navarro, released on June 19, 2001 on Capitol.
</item 48>

<item 49>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 49>

<item 50>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 50>

<item 51>
Gift of Screws
Gift of Screws is the fifth solo album by American musician and Fleetwood Mac vocalist/guitarist Lindsey Buckingham, and was released on September 15, 2008.
"Gift of Screws" peaked at #48 on the Billboard 200 album chart in September 2008. Additionally, it also reached number #15 on the Billboard Rock Album Chart.
</item 51>

<item 52>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 52>

<item 53>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 53>

<item 54>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 54>

<item 55>
Licence to Kill (soundtrack)
``Licence to Kill ''-- Gladys Knight`` Wedding Party'' -- Ivory ``Dirty Love ''-- Tim Feehan`` Pam'' ``If You Asked Me To ''-- Patti LaBelle`` James & Felix on
Their Way to Church'' ``His Funny Valentine ''`` Sanchez Is in the Bahamas / Shark Fishing'' ``Ninja ''`` Licence Revoked''
</item 55>

<item 56>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 56>

<item 57>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 57>

<item 58>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 58>

<item 59>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 59>

<item 60>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 60>

<item 61>
Mansell Richard James
Captain Mansell Richard James (18 June 1893 – c. 2 June 1919) was a Canadian-born World War I flying ace credited with 11 confirmed aerial victories. He
disappeared after setting a postwar aviation record for prize money, and was the object of repeated searches throughout the years.
</item 61>

<item 62>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 62>

<item 63>
Tijuana Jazz
Tijuana Jazz is an album by American jazz vibraphonist Gary McFarland and trumpeter Clark Terry featuring performances recorded in 1965 for the Impulse! label.
The album was also released in the UK on the HMV label as CLP3541.
</item 63>

<item 64>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 64>

<item 65>
Get Right with the Man
Get Right with the Man is the fourth studio album released by American musical duo Van Zant. It was released in 2005 by Columbia Records. It peaked at number 2
on the Top Country Albums chart, and was certified Gold by the RIAA. The album includes the singles "Help Somebody", "Nobody Gonna Tell Me What to Do" and
"Things I Miss the Most".
</item 65>

<item 66>
The End of It All
The End of It All is the 37th release by avant-folk/blues singer/songwriter Jandek, released by his own Corwood Industries label (#0775). It was his second of
four released in 2004. Jandek returns to electric guitar on the album, though his playing style and guitar tone sound like an electrified version of the
acoustic playing on "The Humility of Pain" and "The Place". It began a series of more romantically focused albums.
</item 66>

<item 67>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 67>

<item 68>
Take It to the Limit (Eagles song)
The song was written by Eagles' members Randy Meisner, Don Henley and Glenn Frey. Meisner, who sang lead on it, says the song began as his solo composition. As
it remained unfinished when time came for the One of These Nights album to be recorded, Henley and Frey assisted Meisner in completing it. Meisner's performance
of the song was popular with the audience in Eagles' concerts, but disputes over his reluctance to perform it would also directly lead to Meisner's departure
from the band.
</item 68>

<item 69>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 69>

<item 70>
Statiras Records
Statiras Records is a sub-label of Progressive Records which Progressive founder Gus Statiras launched in the 1980s that recorded jazz musical artists for
release on LP and CD.
</item 70>

<item 71>
Sky Saxon
In 2008, Saxon and the Seeds collaborated on some new songs and recordings with Billy Corgan of the Smashing Pumpkins. Saxon later appeared in the music video
of the Smashing Pumpkins' song "Superchrist". Sky Saxon's last performance and recording was done in Austin, Texas.
</item 71>

<item 72>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 72>

<item 73>
Courtesy of the Red, White and Blue (The Angry American)
``Courtesy of the Red, White and Blue (The Angry American) ''is a song written and recorded by American country music artist Toby Keith. The song was written in
late 2001, and was inspired by Keith's father's death in March 2001, as well as the September 11, 2001 attacks on the United States later that year. It was
released in May 2002 as the lead single from the album, Unleashed. The song topped the Billboard Hot Country Singles & Tracks chart and reached number 25 on the
Billboard Hot 100 chart becoming his biggest solo hit on that chart.
</item 73>

<item 74>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 74>

<item 75>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 75>

<item 76>
Don't Stop Believin'
A reprise of the Pilot version is featured in the 2015 episode`` 2009''.
</item 76>

<item 77>
List of Star Trek composers and music
Composer Movie score Series theme Incidental music Paul Baillargeon Deep Space Nine, Voyager, Enterprise David Bell Deep Space Nine, Voyager, Enterprise Velton
Ray Bunch Enterprise Jay Chattaway The Next Generation, Deep Space Nine, Voyager, Enterprise Alexander Courage Star Trek: The Original Series The Original
Series George Duning The Original Series Cliff Eidelman Star Trek VI: The Undiscovered Country Gerald Fried The Original Series, including the famous ``Star
Trek fight music ''introduced in the episode`` Amok Time'' Michael Giacchino Star Trek Star Trek Into Darkness Star Trek Beyond Jerry Goldsmith Star Trek: The
Motion Picture Star Trek V: The Final Frontier Star Trek: First Contact (with son Joel) Star Trek: Insurrection Star Trek: Nemesis The Next Generation Voyager
James Horner Star Trek II: The Wrath of Khan Star Trek III: The Search for Spock Ron Jones The Next Generation Sol Kaplan The Original Series, including the
well - regarded score for the episode ``The Doomsday Machine ''.
</item 77>

<item 78>
This Ain't No Rag, It's a Flag
"This Ain't No Rag, It's a Flag", is a song written and performed by the Charlie Daniels Band and released as a bonus track on their 2001 album "Live!". It was
released in November 2001 as the first and only single from the live album. This song was written in response to the September 11 attacks. Its peak position was
number 33 on the US Country charts. The song is his highest-charted single since 1989's "Simple Man".
</item 78>

<item 79>
Night Rocker
Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record
producer Joel Diamond.
</item 79>

<item 80>
Ornament Records
Ornament Records is a German record label set up in 1972 by Siegfried A. "Ziggy" Christmann. It initially specialised in issuing live recordings of blues
artists who were touring Germany. Soon the label started releasing jazz and German (especially Moselle Franconian) folk music as well.
</item 80>

<item 81>
The Master Gunfighter
The Master Gunfighter is a film released in 1975 in Panavision, written and produced by Tom Laughlin, who also played the lead as Finley. "The Master
Gunfighter" is mainly a remake of the 1969 Japanese film "Goyokin", although the story revolves around a true incident in the early 1800s involving massacred
Indians that occurred in the vicinity of Goleta, California.
</item 81>

<item 82>
The Lost Trident Sessions
The Lost Trident Sessions is a studio album by jazz fusion group the Mahavishnu Orchestra, released on 21 September 1999 through Sony Music Entertainment. It
was originally recorded in June 1973 at Trident Studios but was not released until 26 years later. According to the album's detailed liner notes, in November
1998 Columbia Records producer Bob Belden stumbled upon two quarter-inch tapes in Columbia's Los Angeles vault whilst gathering material for a remastered
reissue of the Mahavishnu Orchestra's 1973 album "Birds of Fire". The tapes were otherwise unlabelled besides the recording location, but upon further
inspection, they were revealed to be the two-track mixes for what would have been the Mahavishnu Orchestra's third studio album at the time.
</item 82>

<item 83>
Thrill of a Lifetime (album)
Thrill of a Lifetime is the second album (and the last to feature Mark Free on vocals) by the American hard rock band King Kobra, released in 1986 by Capitol
Records. The album features "Iron Eagle (Never Say Die)", the theme song of the 1986 film "Iron Eagle".
</item 83>

<item 84>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 84>

<item 85>
Paint It Black
The song plays during the end credits of the films Full Metal Jacket and The Devil's Advocate. In TV, it was used as the opening theme song to the series Tour
of Duty and for the end credits to part five of The Vietnam War documentary series. It was featured in the Call of Duty: Black Ops III and The Mummy trailers.
The Pittsburgh Pirates of Major League Baseball use the song as part of their ``Black Out ''promotions. An orchestral arrangement of the song has been used in
multiple episodes of the TV series Westworld. R&B singer Ciara would later cover the song for the soundtrack of the 2015 film The Last Witch Hunter.
</item 85>

<item 86>
Theme from The Dukes of Hazzard (Good Ol' Boys)
``Theme from The Dukes of Hazzard (Good Ol 'Boys) ''Single by Waylon Jennings from the album Music Man B - side`` It's Alright'' Released August 1980 Format 7
''Recorded 1980 Genre Country Length 2: 06 Label RCA 12067 Songwriter (s) Waylon Jennings Producer (s) Richie Albright Waylon Jennings singles chronology
``Clyde'' (1980)`` Theme from The Dukes of Hazzard (Good Ol' Boys) ''(1980) ``Storms Never Last'' (1981)`` Clyde ''(1980) ``Theme from The Dukes of Hazzard
(Good Ol 'Boys)'' (1980)`` Storms Never Last ''(duet with Jessi Colter) (1981)
</item 86>

<item 87>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 87>

<item 88>
Sound barrier
On 14 October 1947, just under a month after the United States Air Force had been created as a separate service, the tests culminated in the first manned
supersonic flight, piloted by Air Force Captain Charles ``Chuck ''Yeager in aircraft # 46 - 062, which he had christened Glamorous Glennis. The rocket - powered
aircraft was launched from the bomb bay of a specially modified B - 29 and glided to a landing on a runway. XS - 1 flight number 50 is the first one where the
X-1 recorded supersonic flight, at Mach 1.06 (361 m / s, 1,299 km / h, 807.2 mph) peak speed; however, Yeager and many other personnel believe Flight # 49 (also
with Yeager piloting), which reached a top recorded speed of Mach 0.997 (339 m / s, 1,221 km / h), may have, in fact, exceeded Mach 1. (The measurements were
not accurate to three significant figures and no sonic boom was recorded for that flight.)
</item 88>

<item 89>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 89>

<item 90>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 90>

<item 91>
All That Echoes
All That Echoes is the sixth studio album by American singer-songwriter Josh Groban, produced by Rob Cavallo. The album debuted at number one on the "Billboard"
200, selling 145,000 copies in its first week. The album has sold 532,000 copies in the United States as of April 2015.
</item 91>

<item 92>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 92>

<item 93>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 93>

<item 94>
Back to the Future (soundtrack)
Back to the Future: Music from the Motion Picture Soundtrack is the soundtrack album to the film of the same name. It was released on July 8, 1985 by MCA
Records. The album included two tracks culled from Alan Silvestri's compositions for the film, two tracks from Huey Lewis and the News, two songs played by the
fictional band Marvin Berry and The Starlighters, one played by Marty McFly and The Starlighters, and two pop songs that are only very briefly heard in the
background of the film.
</item 94>

<item 95>
Face of a Fighter
Face of a Fighter is an album by country singer Willie Nelson. It was recorded in 1961 but released in 1978 when Nelson founded his own label company, Lone Star
Records.
</item 95>

<item 96>
Never Too Loud
Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning
record producer Nick Raskulinecz.
</item 96>

<item 97>
Honey in the Lion's Head
Honey in the Lion's Head is an album by folk singer/guitarist Greg Brown. It is his second release on the Trailer Records label.
</item 97>

<item 98>
Guitar Moods
Guitar Moods is an album by American jazz guitarist Mundell Lowe featuring tracks recorded in 1956 for the Riverside label.
</item 98>

<item 99>
Guild Guitar Company
The Guild Guitar Company is a United States-based guitar manufacturer founded in 1952 by Alfred Dronge, a guitarist and music-store owner, and George Mann, a
former executive with the Epiphone Guitar Company. The brand name currently exists as a brand under Córdoba Music Group.
</item 99>

<item 100>
It's Garry Shandling's Show
The series' theme song was ``This is the Theme to Garry's Show '', sung by Los Angeles musician Bill Lynch. The song's lyrics are self - referential, explaining
how the song came to be (`` Garry called me up and asked if I would write his theme song'') and asking what the listener thinks of it.
</item 100>
=== END ITEM id=dc8c05af44e2ad9b ===
