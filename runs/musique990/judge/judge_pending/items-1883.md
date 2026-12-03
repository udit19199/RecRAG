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

=== ITEM id=66fb6a507701062e ===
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
List of Star Trek composers and music
Composer Movie score Series theme Incidental music Paul Baillargeon Deep Space Nine, Voyager, Enterprise David Bell Deep Space Nine, Voyager, Enterprise Velton
Ray Bunch Enterprise Jay Chattaway The Next Generation, Deep Space Nine, Voyager, Enterprise Alexander Courage Star Trek: The Original Series The Original
Series George Duning The Original Series Cliff Eidelman Star Trek VI: The Undiscovered Country Gerald Fried The Original Series, including the famous ``Star
Trek fight music ''introduced in the episode`` Amok Time'' Michael Giacchino Star Trek Star Trek Into Darkness Star Trek Beyond Jerry Goldsmith Star Trek: The
Motion Picture Star Trek V: The Final Frontier Star Trek: First Contact (with son Joel) Star Trek: Insurrection Star Trek: Nemesis The Next Generation Voyager
James Horner Star Trek II: The Wrath of Khan Star Trek III: The Search for Spock Ron Jones The Next Generation Sol Kaplan The Original Series, including the
well - regarded score for the episode ``The Doomsday Machine ''.
</item 1>

<item 2>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 2>

<item 3>
The Master Gunfighter
The Master Gunfighter is a film released in 1975 in Panavision, written and produced by Tom Laughlin, who also played the lead as Finley. "The Master
Gunfighter" is mainly a remake of the 1969 Japanese film "Goyokin", although the story revolves around a true incident in the early 1800s involving massacred
Indians that occurred in the vicinity of Goleta, California.
</item 3>

<item 4>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 4>

<item 5>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 5>

<item 6>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 6>

<item 7>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 7>

<item 8>
Top Gun Anthem
``Top Gun Anthem ''is an instrumental rock composition and the theme for the 1986 film Top Gun. Harold Faltermeyer wrote the music. Steve Stevens played guitar
on the recording. In the film, the full song is heard in the film's ending scene.
</item 8>

<item 9>
Meteor Records
The label was not a success and by 1956 it was clear that the growing teenage rock 'n roll market was not buying Southern based blues. In 1957 Meteor Records
issued its last recording and the Bihari brothers consolidated their labels in Los Angeles. The last issue by Meteor was in late 1957. Although the label did
not succeed economically, it was an innovative effort on the part of the Bihari brothers to broaden the musical base.
</item 9>

<item 10>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 10>

<item 11>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 11>

<item 12>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 12>

<item 13>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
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
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 15>

<item 16>
Licence to Kill (soundtrack)
``Licence to Kill ''-- Gladys Knight`` Wedding Party'' -- Ivory ``Dirty Love ''-- Tim Feehan`` Pam'' ``If You Asked Me To ''-- Patti LaBelle`` James & Felix on
Their Way to Church'' ``His Funny Valentine ''`` Sanchez Is in the Bahamas / Shark Fishing'' ``Ninja ''`` Licence Revoked''
</item 16>

<item 17>
Thrill of a Lifetime (album)
Thrill of a Lifetime is the second album (and the last to feature Mark Free on vocals) by the American hard rock band King Kobra, released in 1986 by Capitol
Records. The album features "Iron Eagle (Never Say Die)", the theme song of the 1986 film "Iron Eagle".
</item 17>

<item 18>
The Lost Trident Sessions
The Lost Trident Sessions is a studio album by jazz fusion group the Mahavishnu Orchestra, released on 21 September 1999 through Sony Music Entertainment. It
was originally recorded in June 1973 at Trident Studios but was not released until 26 years later. According to the album's detailed liner notes, in November
1998 Columbia Records producer Bob Belden stumbled upon two quarter-inch tapes in Columbia's Los Angeles vault whilst gathering material for a remastered
reissue of the Mahavishnu Orchestra's 1973 album "Birds of Fire". The tapes were otherwise unlabelled besides the recording location, but upon further
inspection, they were revealed to be the two-track mixes for what would have been the Mahavishnu Orchestra's third studio album at the time.
</item 18>

<item 19>
Paint It Black
The song plays during the end credits of the films Full Metal Jacket and The Devil's Advocate. In TV, it was used as the opening theme song to the series Tour
of Duty and for the end credits to part five of The Vietnam War documentary series. It was featured in the Call of Duty: Black Ops III and The Mummy trailers.
The Pittsburgh Pirates of Major League Baseball use the song as part of their ``Black Out ''promotions. An orchestral arrangement of the song has been used in
multiple episodes of the TV series Westworld. R&B singer Ciara would later cover the song for the soundtrack of the 2015 film The Last Witch Hunter.
</item 19>

<item 20>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 20>

<item 21>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 21>

<item 22>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 22>

<item 23>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 23>

<item 24>
Statiras Records
Statiras Records is a sub-label of Progressive Records which Progressive founder Gus Statiras launched in the 1980s that recorded jazz musical artists for
release on LP and CD.
</item 24>

<item 25>
Terry Nelson (musician)
Terry Nelson Skinner (born August 24, 1947) was an American disc jockey from Russellville, Alabama, United States. Together with a group of studio musicians,
Nelson released a single in 1971 under the name C. Company featuring Terry Nelson. The single, entitled "Battle Hymn of Lt. Calley", was a spoken-word recording
with a musical background which defended William Calley and the incident at My Lai, for which Calley was court-martialed in 1970-71. Originally issued on a
small local label, Quickit Records, it was reissued nationally on Plantation Records in April 1971. The single reached No. 37 on the "Billboard" Hot 100 charts
and No. 49 on Hot Country Songs.
</item 25>

<item 26>
Theme from The Greatest American Hero (Believe It or Not)
``Believe It or Not ''is a song composed by Mike Post (music) and Stephen Geyer (lyrics) and sung by American singer Joey Scarbury. It serves as the theme song
for the television series The Greatest American Hero. The track was later included on Scarbury's 1981 debut album America's Greatest Hero.
</item 26>

<item 27>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 27>

<item 28>
Theme from The Dukes of Hazzard (Good Ol' Boys)
``Theme from The Dukes of Hazzard (Good Ol 'Boys) ''Single by Waylon Jennings from the album Music Man B - side`` It's Alright'' Released August 1980 Format 7
''Recorded 1980 Genre Country Length 2: 06 Label RCA 12067 Songwriter (s) Waylon Jennings Producer (s) Richie Albright Waylon Jennings singles chronology
``Clyde'' (1980)`` Theme from The Dukes of Hazzard (Good Ol' Boys) ''(1980) ``Storms Never Last'' (1981)`` Clyde ''(1980) ``Theme from The Dukes of Hazzard
(Good Ol 'Boys)'' (1980)`` Storms Never Last ''(duet with Jessi Colter) (1981)
</item 28>

<item 29>
Courtesy of the Red, White and Blue (The Angry American)
``Courtesy of the Red, White and Blue (The Angry American) ''is a song written and recorded by American country music artist Toby Keith. The song was written in
late 2001, and was inspired by Keith's father's death in March 2001, as well as the September 11, 2001 attacks on the United States later that year. It was
released in May 2002 as the lead single from the album, Unleashed. The song topped the Billboard Hot Country Singles & Tracks chart and reached number 25 on the
Billboard Hot 100 chart becoming his biggest solo hit on that chart.
</item 29>

<item 30>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 30>

<item 31>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 31>

<item 32>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 32>

<item 33>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 33>

<item 34>
Night Rocker
Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record
producer Joel Diamond.
</item 34>

<item 35>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 35>

<item 36>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 36>

<item 37>
Guild Guitar Company
The Guild Guitar Company is a United States-based guitar manufacturer founded in 1952 by Alfred Dronge, a guitarist and music-store owner, and George Mann, a
former executive with the Epiphone Guitar Company. The brand name currently exists as a brand under Córdoba Music Group.
</item 37>

<item 38>
Back to the Future (soundtrack)
Back to the Future: Music from the Motion Picture Soundtrack is the soundtrack album to the film of the same name. It was released on July 8, 1985 by MCA
Records. The album included two tracks culled from Alan Silvestri's compositions for the film, two tracks from Huey Lewis and the News, two songs played by the
fictional band Marvin Berry and The Starlighters, one played by Marty McFly and The Starlighters, and two pop songs that are only very briefly heard in the
background of the film.
</item 38>

<item 39>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 39>

<item 40>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 40>

<item 41>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 41>

<item 42>
Trigger Happy!
Trigger Happy! is the sole album led by American jazz double bassist Trigger Alpert which was recorded in 1956 for the Riverside label. The album was also
issued under Zoot Sims Al Cohn and Tony Scott's names as East Coast Sounds.
</item 42>

<item 43>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 43>

<item 44>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 44>

<item 45>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 45>

<item 46>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 46>

<item 47>
The Joey Heatherton Album
The Joey Heatherton Album is a 1972 album by Joey Heatherton. Her cover of the 1957 Ferlin Husky song "Gone" became a minor hit, but the album didn't do
particularly well. Tony Scotti and Tommy Oliver produced and arranged it. It was mixed by Michael Lloyd.
</item 47>

<item 48>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 48>

<item 49>
Back to the Future (soundtrack)
``The Washington Post ''- Composed by John Philip Sousa`` Mr. Sandman'' - Performed by The Four Aces ``The Ballad of Davy Crockett ''- Performed by Fess
Parker`` Pledging My Love'' - Performed by Johnny Ace ``Out the Window ''- Performed by Edward Van Halen
</item 49>

<item 50>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 50>
=== END ITEM id=66fb6a507701062e ===

=== ITEM id=88a5d493980aad07 ===
Gold sentences and facts:
Sentence 0: Shaddix served as the host of the MTV show "Scarred" for the entirety of the show's cycle, presenting both seasons and all 20 episodes of the show, which spanned from April 10 to September 18, 2007. Shaddix would ultimately leave the show due to touring demands with Papa Roach. The name of the show was based on the Papa Roach song "Scars".
  Fact 0.0: Shaddix served as the host of the MTV show 'Scarred' for the entirety of the show's cycle.
  Fact 0.1: Shaddix presented both seasons of 'Scarred'.
  Fact 0.2: Shaddix presented all 20 episodes of 'Scarred'.
  Fact 0.3: The episodes of 'Scarred' spanned from April 10 to September 18, 2007.
  Fact 0.4: Shaddix would ultimately leave 'Scarred' due to touring demands with Papa Roach.
  Fact 0.5: The name of 'Scarred' was based on the Papa Roach song 'Scars'.
Sentence 1: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 1.0: The city had a population of 1,307,402 according to the 2010 census.
  Fact 1.1: The city has a land area of 372.1 square miles (963.7 km2).
  Fact 1.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 1.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 1.4: The urban area of San Diego is the third-largest urban area in California, after the Los Angeles and San Francisco metropolitan areas.
  Fact 1.5: The Los Angeles and San Francisco metropolitan areas, along with the Riverside–San Bernardino area, form metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 1.6: The San Diego metropolitan area had a total population of 3,095,313 at the 2010 census.
Sentence 2: Prince Alexander Golitzen (Golitsyn), (Moscow, February 28, 1908San Diego, July 26, 2005) was a Russian-born American production designer who oversaw art direction on more than 300 movies.
  Fact 2.0: Prince Alexander Golitzen (Golitsyn) was born in Moscow on February 28, 1908.
  Fact 2.1: Prince Alexander Golitzen (Golitsyn) died in San Diego on July 26, 2005.
  Fact 2.2: Prince Alexander Golitzen (Golitsyn) was a Russian-born American production designer.
  Fact 2.3: Prince Alexander Golitzen (Golitsyn) oversaw art direction on more than 300 movies.
Sentence 3: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 3.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 3.1: Papa Roach was formed in 1993.
  Fact 3.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.

Retrieved items:
<item 1>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 1>

<item 2>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 2>

<item 3>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 3>

<item 4>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 4>

<item 5>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 5>

<item 6>
Papa Roach
Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry
Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
</item 6>

<item 7>
Alexander Golitzen
Prince Alexander Golitzen (Golitsyn), (Moscow, February 28, 1908San Diego, July 26, 2005) was a Russian-born American production designer who oversaw art
direction on more than 300 movies.
</item 7>

<item 8>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 8>

<item 9>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 9>

<item 10>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 10>
=== END ITEM id=88a5d493980aad07 ===

=== ITEM id=66dd181d6e214ca7 ===
Gold sentences and facts:
Sentence 0: After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
  Fact 0.0: After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft.
  Fact 0.1: Toronto FC dealt Cancela to the Colorado Rapids in April of the following year in exchange for a Youth International slot.
  Fact 0.2: The Youth International slot was to be held by Toronto until 2009.
  Fact 0.3: The Colorado Rapids waived Cancela before the 2008 season.
Sentence 1: The Colorado Rapids are an American professional soccer club based in the Denver suburb of Commerce City, Colorado. The Rapids compete in Major League Soccer (MLS) as a member of the Western Conference. The franchise began play in 1996 as one of the charter clubs in MLS.
  Fact 1.0: The Colorado Rapids are an American professional soccer club.
  Fact 1.1: The Colorado Rapids are based in the Denver suburb of Commerce City, Colorado.
  Fact 1.2: The Colorado Rapids compete in Major League Soccer (MLS).
  Fact 1.3: The Colorado Rapids compete as a member of the Western Conference.
  Fact 1.4: The Colorado Rapids franchise began play in 1996.
  Fact 1.5: The Colorado Rapids were one of the charter clubs in MLS.

Retrieved items:
<item 1>
Tucson Amigos
The Tucson Amigos were a soccer club based in Tucson, Arizona that competed in the SISL, USISL and United Soccer Leagues. Founder of the Tucson Amigos was
Dennis Archer a local business owner of the Tucson Amigos Indoor Soccer Center.
</item 1>

<item 2>
David Beckham
By Christmas 2004, with the team sitting in second position in the league, García Remón was dismissed, and Vanderlei Luxemburgo became the new head coach.
However, the well-travelled Brazilian failed to inspire the team to the title as Real again finished the season in second position. On 3 December 2005, Beckham
was sent off for the third time that season in a league match against Getafe CF. A day later Luxemburgo was sacked and was replaced by Juan Ramón López Caro. By
the end of that season, Beckham led La Liga in number of assists.
</item 2>

<item 3>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 3>

<item 4>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 4>

<item 5>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 5>

<item 6>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 6>

<item 7>
Inter Club d'Escaldes
Inter Club d'Escaldes was founded in Escaldes-Engordany in 1991 and being founder member of Primera Divisió in 1995, the Premier League of Andorra. The club was
playing since then in the top flight until April 2015 when the team was relegated after finishing 8th in the regular league. The club returned in Primera
Divisió after two seasons, in May 2017.
</item 7>

<item 8>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 8>

<item 9>
List of La Liga top scorers
La Liga's all - time top goalscorer is Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's
Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel
Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top
scorer in five seasons.
</item 9>

<item 10>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 10>

<item 11>
Manchester City F.C.
The club's most successful period was in the late 1960s and early 1970s, when they won the League Championship, FA Cup, League Cup and European Cup Winners' Cup
under the management team of Joe Mercer and Malcolm Allison. After losing the 1981 FA Cup Final, the club went through a period of decline, culminating in
relegation to the third tier of English football for the only time in their history in 1998. Having regained their Premier League status in the early 2000s, the
club was purchased in 2008 by Abu Dhabi United Group and has since become one of the wealthiest in the world. Since 2011, the club have won five major honours,
including the Premier League in 2012 and 2014.
</item 11>

<item 12>
Christian Sánchez (Mexican footballer)
Christian Emmanuel Sánchez Narváez (born April 4, 1989 in Guadalajara, Jalisco) is a Mexican football defender who plays for Alebrijes de Oaxaca in Ascenso MX.
Sánchez was a member of the 2005 FIFA U-17 World Championship squad that won the championship. Sánchez was transferred to Monarcas Morelia on December 14, 2009
but was released after the season.
</item 12>

<item 13>
Jorge Posada
Jorge Rafael Posada Villeta (born August 17, 1971) is a Puerto Rican former professional baseball catcher who played 17 seasons in Major League Baseball (MLB)
for the New York Yankees. Posada produced strong offensive numbers for his position, recording a .273 batting average, 275 home runs, and 1,065 runs batted in
(RBIs) during his career. A switch hitter, Posada was a five-time All-Star, won five Silver Slugger Awards, and was on the roster for four World Series
championship teams.
</item 13>

<item 14>
Kalamazoo Kingdom
Kalamazoo Kingdom were an American soccer team, founded in 1996. The team was a member of the United Soccer Leagues Premier Development League (PDL), the fourth
tier of the American Soccer Pyramid, until 2006, when the team left the league and the franchise was terminated.
</item 14>

<item 15>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 15>

<item 16>
Frank Campos
Born in Havana, Campos played in organized baseball for nine seasons (1944–1945; 1948–1954). He made his debut with Washington after winning the 1951 batting
championship of the Class B Tri-State League, batting .368 with 177 hits. In his debut game for the Senators on September 11, 1951, Campos doubled in his first
MLB at bat off Howie Judson of the Chicago White Sox. He continued his hot streak by racking up four multi-hit games in his next seven Major League appearances,
and batted .423 with 11 hits in 26 at bats during his September trial.
</item 16>

<item 17>
Tony Peña
Tony Peña Peña in 2012 Catcher / Manager Born: (1957 - 06 - 04) June 4, 1957 (age 61) Monte Cristi, Dominican Republic Batted: Right Threw: Right MLB debut
September 1, 1980, for the Pittsburgh Pirates Last MLB appearance September 28, 1997, for the Houston Astros MLB statistics Batting average. 260 Home runs 107
Runs batted in 708 Managerial record 198 -- 285 Winning%. 410 Teams As player Pittsburgh Pirates (1980 -- 1986) St.
</item 17>

<item 18>
FC Barcelona
On 4 January 2016, Barcelona's transfer ban ended. The same day, they registered 77 players across all categories and ages, and both last summer signings Arda
Turan and Aleix Vidal became eligible to play with the first team. On 10 February, qualifying for the sixth Copa del Rey final in the last eight seasons, Luis
Enrique’s Barcelona broke the club's record of 28 consecutive games unbeaten in all competitions set by Guardiola’s team in the 2010–11 season, with a 1–1 draw
with Valencia in the second leg of the 2015–16 Copa del Rey.
</item 18>

<item 19>
Montreal Expos
Immediately after the minor league Triple - A Montreal Royals folded in 1960, political leaders in Montreal sought an MLB franchise, and when the National
League evaluated expansion candidates for the 1969 season, it awarded a team to Montreal. Named after the Expo 67 World's Fair, the Expos originally played at
Jarry Park Stadium before moving to Olympic Stadium in 1977. The Expos failed to post a winning record in any of their first ten seasons. The team won its only
division title in the strike - shortened 1981 season, but lost the 1981 National League Championship Series (NLCS) to the Los Angeles Dodgers. The team was sold
in 1991 by its majority, founding owner, Charles Bronfman, to a consortium headed by Claude Brochu. Felipe Alou was promoted to the team's field manager in
1992, becoming MLB's first Dominican - born manager. He led the team to four winning seasons, including 1994, where the Expos had the best record in baseball
before a players' strike ended the season. Alou became the Expos leader in games managed (1409).
</item 19>

<item 20>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 20>

<item 21>
Pittsburgh Condors
The Pittsburgh Condors were a professional basketball team in the original American Basketball Association. Originally called the Pittsburgh Pipers, they were a
charter franchise of the ABA and captured the first league title. The team played their home games in Pittsburgh's Civic Arena.
</item 21>

<item 22>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 22>

<item 23>
José Cancela
After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in
exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
</item 23>

<item 24>
FA Cup
Chasetown, whilst playing at Level 8 of English football during the 2007–08 competition, are the lowest-ranked team to play in the Third Round Proper (final 64,
of 731 teams entered that season). Chasetown was then a member of the Southern League Division One Midlands (a lower level within the Southern Football League),
when they lost to Football League Championship (Level 2) team Cardiff City, the eventual FA Cup runners-up that year. Their success earned the lowly
organisation over £60,000 in prize money.
</item 24>

<item 25>
Ulises Solís
José Ulises Solís Perez (born August 28, 1981 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer and is the current IBF light Flyweight champion.
He recently got into a street fight with light middleweight champ Saul Alvarez and had his jaw broken. He plans on pressing charges against Alvarez. His brother
also is current WBA Super Featherweight Champion Jorge Solís.
</item 25>

<item 26>
Alain Gustave
Alain Gustave (born October 5, 1986) is a Haitian soccer player who currently plays for Sevilla FC Puerto Rico of the Puerto Rico Soccer League. He also plays
for the Haiti national football team.
</item 26>

<item 27>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 27>

<item 28>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 28>

<item 29>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 29>

<item 30>
Steve Bell (soccer)
Steve Bell (born January 7, 1975) is a retired American soccer midfielder who played professionally in the Continental Indoor Soccer League and USL A-League. He
is a play-by-play soccer broadcaster and sideline reporter for the Fox Soccer Channel.
</item 30>

<item 31>
Hugo Casillas
Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena
Soccer League.
</item 31>

<item 32>
FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the
Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season,
Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their
second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
</item 32>

<item 33>
Polideportivo Huerta del Rey
Polideportivo Huerta del Rey is an arena located in Valladolid, Spain. It is primarily used for team handball and is the home arena of BM Atlético Valladolid
and BM Aula Cultural. From 1976 to 1985 it was the home of CB Valladolid in basketball, before moving to the Pabellón Polideportivo Pisuerga which is used by
the handball team for European matches. The arena holds 3,500 people.
</item 33>

<item 34>
Francisco Bojado
Francisco Bojado (born May 11, 1983 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer in the Light Welterweight division and represented Mexico
at the 2000 Olympic Games. He's a former IBA Continental, WBC Youth World, and WBC Continental Americas Light Welterweight Champion. Francisco is also the
brother of amateur boxer, Angel Bojado.
</item 34>

<item 35>
Julio César Benítez
Julio César Benítez Amodeo (October 1, 1940 – April 6, 1968) was an Uruguayan footballer, known for his time in FC Barcelona from 1961 until his surprising
death in 1968.
</item 35>

<item 36>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 36>

<item 37>
Amanda Cinalli
Amanda Cinalli (born May 10, 1986, in Cleveland, Ohio) is an American soccer forward who played for Atlanta Beat of Women's Professional Soccer, Chicago Red
Stars in Women's Premier Soccer League Elite and was a member of the United States U-23 women's national soccer team. She attended Laurel School in Shaker
Heights, Ohio, and Notre Dame University
</item 37>

<item 38>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 38>

<item 39>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 39>

<item 40>
Tom Liner
Tom Liner (born November 27, 1970, in Redwood City, California) is a former U.S. soccer goalkeeper who currently coaches the Foothill College men’s soccer team.
He played two seasons in Major League Soccer with the San Jose Clash as well as in the USISL and lower Austrian divisions.
</item 40>

<item 41>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 41>

<item 42>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 42>

<item 43>
Preki
Louis Storm. He played two seasons in St. Louis before being bought by Everton manager Howard Kendall for GBP 100,000 in the summer of 1992 following a trial.
He made 53 appearances for the Blues, 28 of those as a substitute. In June 1994, Preki signed with the San Jose Grizzlies of the Continental Indoor Soccer
League where he rejoined Bob McNab from his Tacoma days. He played eight games, scoring sixteen goals, before returning to England in August 1994 to play for
Portsmouth. On July 5, 1995, the Grizzlies purchased Preki's contract from Portsmouth. He was the CISL's second leading scorer and league MVP.
</item 43>

<item 44>
Bae Hae-min
He began his club career in South Korea with K-League side FC Seoul. He made his debut in the Hauzen Cup, a league cup competition operated by the K-League, in
May 2008 however he moved on loan to Czech Republic side FK Viktoria Žižkov later that year. Bae made his regular league debut for FC Seoul in May 2011 in a
home game against Gyeongnam FC when he came on as a substitute. He would go on to make two further substitute appearances in the league as well as a start in
the league cup competition that season before he left the club.
</item 44>

<item 45>
Mississauga Power
The Mississauga Power were a Canadian professional basketball team based in Mississauga, Ontario, that competed in the National Basketball League of Canada
(NBL). Established in as the Oshawa Power, they played in the Central Division. The Oshawa team began play in the inaugural NBL Canada season, along with the
London Lightning, Moncton Miracles, and Summerside Storm and three Premier Basketball League (PBL) teams.
</item 45>

<item 46>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 46>

<item 47>
UDRA
UDRA (União Desportiva Rei Amador) is a football club that plays in the São Tomé and Príncipe Championship. The team is based in the southern part of the island
of São Tomé in the city of São João dos Angolares and plays at Campo de Ribeira Peixe nearby. The club is named after Rei Amador, a slave king in Angolares
mythology.
</item 47>

<item 48>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 48>

<item 49>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 49>

<item 50>
Silvio Vella
Silvio Vella (born 8 February 1967 in Toronto) was a professional footballer who played for Rabat Ajax and Hibernians as a defender. He is currently the head
coach of Rabat Ajax.
</item 50>
=== END ITEM id=66dd181d6e214ca7 ===

=== ITEM id=47955c65f8beecdd ===
Gold sentences and facts:
Sentence 0: True Grit is a 1969 American western film. It is the first film adaptation of Charles Portis' 1968 novel of the same name. The screenplay was written by Marguerite Roberts. The film was directed by Henry Hathaway and starred Kim Darby as Mattie Ross and John Wayne as U.S. Marshal Rooster Cogburn. Wayne won his only Academy Award for his performance in this film and reprised his role for the 1975 sequel Rooster Cogburn.
  Fact 0.0: True Grit is a 1969 American western film.
  Fact 0.1: True Grit is the first film adaptation of Charles Portis' 1968 novel of the same name.
  Fact 0.2: The screenplay of True Grit was written by Marguerite Roberts.
  Fact 0.3: True Grit was directed by Henry Hathaway.
  Fact 0.4: True Grit starred Kim Darby as Mattie Ross.
  Fact 0.5: True Grit starred John Wayne as U.S. Marshal Rooster Cogburn.
  Fact 0.6: John Wayne won his only Academy Award for his performance in True Grit.
  Fact 0.7: John Wayne reprised his role as Rooster Cogburn for the 1975 sequel Rooster Cogburn.
Sentence 1: Rooster Cogburn is a 1975 American Western adventure film directed by Stuart Millar and starring John Wayne (in his penultimate film), reprising his role as U.S. Marshal Reuben J. "Rooster" Cogburn, and Katharine Hepburn. Written by Martha Hyer, based on the character Rooster Cogburn created by Charles McColl Portis in his 1968 western novel "True Grit", the film is about an aging one-eyed lawman whose badge was recently suspended for a string of routine arrests that ended in bloodshed. To earn back his badge, he is tasked with bringing down a ring of bank robbers that has hijacked a wagon shipment of nitroglycerin. He is helped by a spinster searching for her father's killer. "Rooster Cogburn" is a sequel to the 1969 film "True Grit".
  Fact 1.0: Rooster Cogburn is a 1975 American Western adventure film.
  Fact 1.1: Rooster Cogburn was directed by Stuart Millar.
  Fact 1.2: Rooster Cogburn stars John Wayne in his penultimate film.
  Fact 1.3: John Wayne reprises his role as U.S. Marshal Reuben J. 'Rooster' Cogburn in Rooster Cogburn.
  Fact 1.4: Rooster Cogburn stars Katharine Hepburn.
  Fact 1.5: Rooster Cogburn was written by Martha Hyer.
  Fact 1.6: Rooster Cogburn is based on the character Rooster Cogburn created by Charles McColl Portis in his 1968 western novel 'True Grit'.
  Fact 1.7: In Rooster Cogburn, an aging one-eyed lawman's badge was recently suspended for a string of routine arrests that ended in bloodshed.
  Fact 1.8: The lawman in Rooster Cogburn must earn back his badge.
  Fact 1.9: To earn back his badge, the lawman is tasked with bringing down a ring of bank robbers.
  Fact 1.10: The ring of bank robbers has hijacked a wagon shipment of nitroglycerin.
  Fact 1.11: The lawman in Rooster Cogburn is helped by a spinster searching for her father's killer.
  Fact 1.12: Rooster Cogburn is a sequel to the 1969 film True Grit.

Retrieved items:
<item 1>
True Grit (1969 film)
True Grit is a 1969 American western film. It is the first film adaptation of Charles Portis' 1968 novel of the same name. The screenplay was written by
Marguerite Roberts. The film was directed by Henry Hathaway and starred Kim Darby as Mattie Ross and John Wayne as U.S. Marshal Rooster Cogburn. Wayne won his
only Academy Award for his performance in this film and reprised his role for the 1975 sequel Rooster Cogburn.
</item 1>

<item 2>
Davy Crockett (1910 film)
Davy Crockett is a 1910 American silent starring Hobart Bosworth as Davy Crockett, with Betty Harte and Tom Santschi. The film was directed by Francis Boggs and
distributed by Selig Polyscope Co. It was commercially released in the United States. With a storyline similar to the 1909 "Davy Crockett – In Hearts United",
this fictional account of Crockett's life has him rescuing his lady love from marrying his rival. The movie ends with Crockett and his girlfriend riding off
together.
</item 2>

<item 3>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 3>

<item 4>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 4>

<item 5>
Rooster Cogburn (film)
Rooster Cogburn is a 1975 American Western adventure film directed by Stuart Millar and starring John Wayne (in his penultimate film), reprising his role as
U.S. Marshal Reuben J. "Rooster" Cogburn, and Katharine Hepburn. Written by Martha Hyer, based on the character Rooster Cogburn created by Charles McColl Portis
in his 1968 western novel "True Grit", the film is about an aging one-eyed lawman whose badge was recently suspended for a string of routine arrests that ended
in bloodshed. To earn back his badge, he is tasked with bringing down a ring of bank robbers that has hijacked a wagon shipment of nitroglycerin. He is helped
by a spinster searching for her father's killer. "Rooster Cogburn" is a sequel to the 1969 film "True Grit".
</item 5>

<item 6>
True Grit (2010 film)
True Grit is a 2010 American Revisionist Western film directed, written, produced, and edited by the Coen brothers and executively produced by Steven Spielberg.
It is the second adaptation of Charles Portis' 1968 novel of the same name, which was previously released in 1969 starring John Wayne and Glen Campbell. This
version stars Hailee Steinfeld as Mattie Ross and Jeff Bridges as Deputy U.S. Marshal Reuben J. "Rooster" Cogburn, along with Matt Damon, Josh Brolin, and Barry
Pepper.
</item 6>

<item 7>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 7>

<item 8>
Scott Cooley
Scott Cooley (1845 – June 1876) was an Old West Texas Ranger and later outlaw, best known for his association with gunman Johnny Ringo.
</item 8>

<item 9>
George Coe
George Coe (May 10, 1929 -- July 18, 2015) was an American stage, film and television actor and voice artist. He did voice - over work in video games, movies
and TV shows. He was a cast member for the first season of Saturday Night Live and voiced Woodhouse in Archer.
</item 9>

<item 10>
Tumbleweeds (1925 film)
Tumbleweeds is a 1925 American Western film starring and produced by William S. Hart. It depicts the Cherokee Strip land rush of 1893. The film is said to have
influenced the Oscar-winning 1931 Western "Cimarron", which also depicts the land rush. The 1939 Astor Pictures' re-release of "Tumbleweeds" includes an
8-minute introduction by the then 75-year-old Hart as he talks about his career and the "glories of the old west." "Tumbleweeds" was Hart's last movie.
</item 10>
=== END ITEM id=47955c65f8beecdd ===
