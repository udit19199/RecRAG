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

=== ITEM id=8f0bbd72d643c4b2 ===
Gold sentences and facts:
Sentence 0: ``Somewhere Over the Rainbow ''Single by Ariana Grande Released June 6, 2017 (2017 - 06 - 06) Format Digital download Genre Pop Length 4: 32 Label Republic Producer (s) E.Y. Harburg Harold Arlen Ariana Grande singles chronology`` Heatstroke'' (2017) ``Somewhere Over the Rainbow ''(2017)`` No Tears Left to Cry'' (2018)
  Fact 0.0: 'Somewhere Over the Rainbow' is a single by Ariana Grande.
  Fact 0.1: 'Somewhere Over the Rainbow' was released on June 6, 2017.
  Fact 0.2: 'Somewhere Over the Rainbow' has the format of a digital download.
  Fact 0.3: 'Somewhere Over the Rainbow' has the genre pop.
  Fact 0.4: 'Somewhere Over the Rainbow' has a length of 4:32.
  Fact 0.5: 'Somewhere Over the Rainbow' was released under the label Republic.
  Fact 0.6: 'Somewhere Over the Rainbow' has the producers E.Y. Harburg and Harold Arlen.
  Fact 0.7: In Ariana Grande's singles chronology, 'Heatstroke' (2017) comes before 'Somewhere Over the Rainbow' (2017).
  Fact 0.8: In Ariana Grande's singles chronology, 'No Tears Left to Cry' (2018) comes after 'Somewhere Over the Rainbow' (2017).
Sentence 1: The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the music video via Instagram. The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
  Fact 1.0: The music video for 'One Last Time' was filmed in early January 2015.
  Fact 1.1: The music video for 'One Last Time' stars Matt Bennett.
  Fact 1.2: Matt Bennett was Ariana Grande's co-star from the Nickelodeon sitcom Victorious.
  Fact 1.3: Max Landis confirmed that one of the voices of the news reporters at the beginning of the music video was actress Elizabeth Gillies.
  Fact 1.4: Elizabeth Gillies co-starred with Ariana Grande and Matt Bennett in Victorious.
  Fact 1.5: Elizabeth Gillies previously appeared in Ariana Grande's music video for her single 'Right There' (2013).
  Fact 1.6: Around the time of the music video, Max Landis revealed 'One Last Time' as Ariana Grande's next single after tweeting a message.
  Fact 1.7: Max Landis's tweet said: 'Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather family and lovers close, one... last... time.'
  Fact 1.8: The lyric video for 'One Last Time' was released on Ariana Grande's official Vevo on February 6, 2015.
  Fact 1.9: The lyric video for 'One Last Time' was released at the same time it was announced that the music video was finished.
  Fact 1.10: On February 12, 2015, three days before the release of the music video, Ariana Grande released a teaser of the music video via Instagram.
  Fact 1.11: The music video for 'One Last Time' was visually presented as found footage.
  Fact 1.12: The music video's found-footage style is similar to Max Landis's previous work Chronicle.
  Fact 1.13: The 'One Last Time' music video was released on Vevo on February 15, 2015.
  Fact 1.14: The 'One Last Time' music video surpassed 100 million views on June 8.
  Fact 1.15: The 'One Last Time' music video made 'Love Me Harder' Ariana Grande's sixth Vevo-certified music video.
  Fact 1.16: 'One Last Time' is Ariana Grande's sixth Vevo-certified music video, after 'Love Me Harder'.

Retrieved items:
<item 1>
Out of the Woods (song)
The accompanying music video directed by Joseph Kahn premiered on Dick Clark's New Year's Rockin 'Eve with Ryan Seacrest on ABC on December 31, 2015. It marked
Swift's and Kahn's fourth collaboration in 1989 following ``Blank Space '',`` Bad Blood'' and ``Wildest Dreams ''. The video was filmed on location in New
Zealand in the mountains of Queenstown and on Bethells Beach. During the filming, a severe storm struck, causing trees to fall around them. After evacuating,
filming resumed a week later.
</item 1>

<item 2>
Over the Rainbow
``Somewhere Over the Rainbow ''Single by Ariana Grande Released June 6, 2017 (2017 - 06 - 06) Format Digital download Genre Pop Length 4: 32 Label Republic
Producer (s) E.Y. Harburg Harold Arlen Ariana Grande singles chronology`` Heatstroke'' (2017) ``Somewhere Over the Rainbow ''(2017)`` No Tears Left to Cry''
(2018)
</item 2>

<item 3>
One Last Time (Ariana Grande song)
"One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha,
Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a
co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On
February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French
singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe
version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
</item 3>

<item 4>
One Last Time (Ariana Grande song)
The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on
February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
</item 4>

<item 5>
...Baby One More Time (song)
In 2011,``... Baby One More Time'' was voted the best music video of the 1990s. It has been featured on all of her greatest hits and other compilation albums.
</item 5>

<item 6>
One Last Time (Ariana Grande song)
The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max
Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in
Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis
revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather
family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same
time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the
music video via Instagram.
</item 6>

<item 7>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 7>

<item 8>
Graph query row:
artist: Ariana Grande
arianaRelationship: None
connectedPerson: None
video: One Last Time music video
starRelationship: PARTICIPATED_IN
personInVideo: Matt Bennett
</item 8>

<item 9>
Just One Last Time
"Just One Last Time" is a song performed by French DJ and music producer David Guetta, featuring vocals from Swedish vocal duo Taped Rai. The track was released
as the second single from the re-release of "Nothing but the Beat", 2.0, and serves as the album's eighth single overall. The song was released via digital
download on November 15, 2012, and was released as a CD single on February 8, 2013. The song is used as the theme song for the film "A Good Day to Die Hard"
(2013).
</item 9>

<item 10>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 10>
=== END ITEM id=8f0bbd72d643c4b2 ===

=== ITEM id=b8132e219fc2d79d ===
Gold sentences and facts:
Sentence 0: Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m. Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
  Fact 0.0: Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt.
  Fact 0.1: Permission to Fly was released on July 22, 2008 to all Limited Too stores only.
  Fact 0.2: Permission to Fly was released on iTunes in September 2008.
  Fact 0.3: Permission to Fly was given a physical release on August 26, 2008.
  Fact 0.4: The worldwide premiere of Permission to Fly was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time.
  Fact 0.5: The encore of Permission to Fly aired on July 21, 2008 at 10:00 a.m. Pacific Time and 1:00 p.m. Eastern Time.
  Fact 0.6: For unknown reasons, Permission to Fly was removed from the iTunes Store on September 19, 2008.
Sentence 1: No Ordinary Girl is the debut album by Jordan Pruitt, released in the United States on February 6, 2007 by Hollywood Records. The album debuted and peaked at number sixty-four on the "Billboard" 200 with 14,000 copies sold in its first week and to date has sold 187,887 in the United States. This album had moderate success because of the songs included in the Disney Channel movies "Read It and Weep" and "Jump In". Pruitt supported the album with "The Cheetah Girls The Party's Just Begun Tour" and "".
  Fact 1.0: No Ordinary Girl is the debut album by Jordan Pruitt.
  Fact 1.1: No Ordinary Girl was released in the United States on February 6, 2007 by Hollywood Records.
  Fact 1.2: No Ordinary Girl debuted and peaked at number sixty-four on the Billboard 200.
  Fact 1.3: No Ordinary Girl sold 14,000 copies in its first week.
  Fact 1.4: No Ordinary Girl has sold 187,887 copies in the United States to date.
  Fact 1.5: No Ordinary Girl had moderate success because of songs included in the Disney Channel movies 'Read It and Weep' and 'Jump In'.
  Fact 1.6: Jordan Pruitt supported No Ordinary Girl with 'The Cheetah Girls The Party's Just Begun Tour'.

Retrieved items:
<item 1>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 1>

<item 2>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 2>

<item 3>
What I'm For
What I'm For is the fifth studio album by American country music artist Pat Green. It was released on January 27, 2009 (see 2009 in country music) on BNA
Records, and produced by Dann Huff. The album is his second for BNA, and his eighth overall. Lead-off single "Let Me" has charted in the Top 20 on the Hot
Country Songs chart, peaking at No. 12.
</item 3>

<item 4>
A Perfect Sky
"A Perfect Sky" is Bonnie Pink's twenty-fifth single and first from the album "Thinking Out Loud". The single was released under the Warner Music Japan label on
June 28, 2006.
</item 4>

<item 5>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 5>

<item 6>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 6>

<item 7>
Let Your Spirit Fly
"Let Your Spirit Fly" is a song performed by Jan Johansen and Pernilla Wahlgren in Sweden's preselection for the Eurovision Song Contest, Melodifestivalen 2003.
The song finished in second place.
</item 7>

<item 8>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 8>

<item 9>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 9>

<item 10>
Hints Allegations and Things Left Unsaid
Hints Allegations and Things Left Unsaid is the debut studio album by the American rock band Collective Soul. It was originally released on an indie label in
Atlanta called Rising Storm Records in 1993. The track "Shine" gained the band attention thanks to college radio. They later signed on with Atlantic Records and
the album was released on CD in 1994 under the Atlantic label.
</item 10>

<item 11>
Gift of Screws
Gift of Screws is the fifth solo album by American musician and Fleetwood Mac vocalist/guitarist Lindsey Buckingham, and was released on September 15, 2008.
"Gift of Screws" peaked at #48 on the Billboard 200 album chart in September 2008. Additionally, it also reached number #15 on the Billboard Rock Album Chart.
</item 11>

<item 12>
Where the Fast Lane Ends
Where the Fast Lane Ends is the 12th country studio album by the American country music group The Oak Ridge Boys, released via MCA Records in 1987. The album
features the singles "This Crazy Love" and "It Takes a Little Rain (To Make Love Grow)".
</item 12>

<item 13>
Flyin' the Koop
Flyin' the Koop is the second solo album by New Orleans drummer Stanton Moore. The album includes funk, rock and jazz. Moore's line-up for "Flyin' the Koop" is
in part a combination of musicians with whom he played at a "SuperJam" at Tipitina's during Jazz Fest 2000.
</item 13>

<item 14>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 14>

<item 15>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 15>

<item 16>
I Feel Lucky
"I Feel Lucky" is a song co-written and recorded by American country artist Mary Chapin Carpenter. It was released in May 1992 as the first single from the
album "Come On Come On". The song reached number 4 on the "Billboard" Hot Country Singles & Tracks chart. The Chipettes recorded a cover of this song for the
1992 album "Chipmunks in Low Places". It was written by Carpenter and Don Schlitz.
</item 16>

<item 17>
Airplay (band)
Airplay was a short-lived American band, formed by David Foster and Jay Graydon. The band released a self-titled album in 1980, containing "Nothin' You Can Do
About It" (originally recorded by The Manhattan Transfer) and a cover of the Earth, Wind & Fire hit "After the Love Has Gone", written by Foster and Graydon
with Bill Champlin.
</item 17>

<item 18>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 18>

<item 19>
Get Right with the Man
Get Right with the Man is the fourth studio album released by American musical duo Van Zant. It was released in 2005 by Columbia Records. It peaked at number 2
on the Top Country Albums chart, and was certified Gold by the RIAA. The album includes the singles "Help Somebody", "Nobody Gonna Tell Me What to Do" and
"Things I Miss the Most".
</item 19>

<item 20>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 20>

<item 21>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 21>

<item 22>
Dream Walkin'
Dream Walkin' is the fourth studio album from American country music artist Toby Keith. His last studio album for Mercury Records before signing with Dreamworks
Records, it was certified gold by the RIAA for sales of 500,000 copies. The tracks "We Were in Love", "I'm So Happy I Can't Stop Crying", "Dream Walkin'", and
"Double Wide Paradise" were all released as singles. Respectively, these reached #2, #2, #5, and #40 on the Hot Country Songs charts, making this the first
studio album of Keith's career not to produce any Number One hits.
</item 22>

<item 23>
Gameface
Gameface is the debut studio album by Filipino pop/R&B singer Jay R, released in the Philippines in August 2003 by Universal Records. He produced the album
together with Ray Brown and Troy Johnson, in partnership with NuLife and his record label. To date, the album has reached Platinum status by the Philippine
Association of the Record Industry (PARI), denoting over 30,000 units sold in the country.
</item 23>

<item 24>
Getting Away with Murder (song)
"Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the
sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's
previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery
which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song
is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in
2005.
</item 24>

<item 25>
Roberta Flack
On her own, Flack scored her second # 1 hit in 1973, ``Killing Me Softly with His Song ''written by Charles Fox and Norman Gimbel, and originally performed by
Lori Lieberman. It was awarded both Record of the Year and Best Pop Vocal Performance, Female at the 1974 Grammy Awards. Its parent album was Flack's biggest -
selling disc, eventually earning double platinum certification. In 1974, Flack released`` Feel Like Makin 'Love,'' which became her third and final # 1 hit to
date on the Hot 100. That same year, Flack sang the lead on a Sherman Brothers song called ``Freedom '', which featured prominently at the opening and closing
of the movie Huckleberry Finn.
</item 25>

<item 26>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 26>

<item 27>
Followin' a Feelin'
Followin' a Feelin' is the third studio album by Australian country music artist Sherrié Austin. It was released in 2001 by WE Records and peaked at No. 43 on
the "Billboard" Top Country Albums chart. The album's only charted single was a cover of Dolly Parton's "Jolene". Austin's version of the song reached No. 55 on
the Hot Country Songs charts in July 2001.
</item 27>

<item 28>
I'm Leaving It Up to You
``I'm Leaving It Up to You ''Single by Dale & Grace from the album I'm Leaving It Up to You B - side`` Stop and Think It Over'' Released September 1963 Format
45 rpm Recorded 1963 Genre Pop, doo - wop Length 2: 13 Label Montel Songwriter (s) Don F. Harris, Dewey Terry Producer (s) Sam Montel Dale & Grace singles
chronology ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964) ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964)
</item 28>

<item 29>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 29>

<item 30>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 30>

<item 31>
Life, Love & Hope
Life, Love & Hope is the sixth studio album by American rock band Boston. It was released on December 3, 2013 by Frontiers Records, making it their first studio
album in eleven years. It is the first album released following the death of Brad Delp. Delp recorded vocals on the songs "Didn't Mean to Fall in Love", "Sail
Away", "Someone", and "Te Quiero Mia", the last of which being a re-arrangement of "I Had a Good Time", from "Corporate America".
</item 31>

<item 32>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 32>

<item 33>
Just Be Free
Just Be Free is a demo album released by Warlock Records featuring music recorded by American singer Christina Aguilera. After finishing her run on "The New
Mickey Mouse Club", a then fifteen-year-old Aguilera began recording the album with New Jersey-based producers Roberts Alleca and Michael Brown. The pair gave
Aguilera the opportunity to use a recording studio and presented her with demo music with the understanding that they could use the material for their own
purpose, but also claiming they would not commercially release the recordings. Musically, the album consisted of dance style tracks as well as ballads, and saw
Aguilera performing in Spanish language songs. The record was conceived to showcase Aguilera's vocals in an effort to reach out to record labels, a venture
which actually backfired after the recordings were not very well received among critics. Six years after the completion of the album and Aguilera had achieved
mainstream success, Brown and Allecca released the record and "Just Be Free" has sold over 128,000 copies in the United States.
</item 33>

<item 34>
Gavin Bradley
Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane
Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered
synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI
Records in 2006.
</item 34>

<item 35>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 35>

<item 36>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 36>

<item 37>
Ticks (song)
``Ticks ''is a song co-written and recorded by American country music artist Brad Paisley. It was released in March 2007 as the first single from the album 5th
Gear. It reached the top of the Billboard Hot Country Songs Chart and was featured as a downloadable track for the video game Guitar Hero: World Tour. Paisley
wrote this song with Kelley Lovelace and Tim Owens.
</item 37>

<item 38>
Ellahy Amen Records
Ellahy Amen Records is an American-French independent avant-garde record label, launched in 2002 by former Pigface member and experimental/avant-garde musician
Leila Bela. The record label is based both in Paris, France and Austin, Texas, United States. Currently, the label has three artists signed to the roster.
</item 38>

<item 39>
Take It to the Limit (Eagles song)
The song was written by Eagles' members Randy Meisner, Don Henley and Glenn Frey. Meisner, who sang lead on it, says the song began as his solo composition. As
it remained unfinished when time came for the One of These Nights album to be recorded, Henley and Frey assisted Meisner in completing it. Meisner's performance
of the song was popular with the audience in Eagles' concerts, but disputes over his reluctance to perform it would also directly lead to Meisner's departure
from the band.
</item 39>

<item 40>
Dragonfly (Masami Okui album)
Dragonfly is the tenth album by Masami Okui, released on 2 February 2005. This album is the first album she released under her own record label company
"Evolution".
</item 40>

<item 41>
Everything That Glitters (Is Not Gold)
"Everything That Glitters (Is Not Gold)" is a song co-written and recorded by American country music artist Dan Seals. It was released in March 1986 as the
third single from the album "Won't Be Blue Anymore". It peaked at number-one in both the United States and Canada. The song was written by Seals and Bob McDill.
</item 41>

<item 42>
Hawk Nelson
Dunn's departure from the band, with Steingard replacing him on vocals marked the shift in the band's genre from fast-paced pop punk to a softer, contemporary
alternative pop rock. On December 11, 2012, Hawk Nelson announced they had signed with Fair Trade Services. "Made" was released on April 2, 2013. The album's
release was preceded by the release of the album's debut single on January 15, 2013, "Words", featuring Bart Millard of MercyMe, which reached No. 1 on the
Christian Hot AC/CHR charts.
</item 42>

<item 43>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 43>

<item 44>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 44>

<item 45>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 45>

<item 46>
Big Blue Note
"Big Blue Note" is a song co-written and recorded by American country music artist Toby Keith. It was released in September 2005 as the third and final single
from Keith's album "Honkytonk University". It peaked at number 5 on the United States country charts. Partway through the single's release, DreamWorks Records
closed its country division, so Keith promoted the album via his own label, Show Dog Nashville. Keith wrote the song with Scotty Emerick.
</item 46>

<item 47>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 47>

<item 48>
Courtesy of the Red, White and Blue (The Angry American)
``Courtesy of the Red, White and Blue (The Angry American) ''is a song written and recorded by American country music artist Toby Keith. The song was written in
late 2001, and was inspired by Keith's father's death in March 2001, as well as the September 11, 2001 attacks on the United States later that year. It was
released in May 2002 as the lead single from the album, Unleashed. The song topped the Billboard Hot Country Singles & Tracks chart and reached number 25 on the
Billboard Hot 100 chart becoming his biggest solo hit on that chart.
</item 48>

<item 49>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 49>

<item 50>
Freedom (Paul McCartney song)
"Freedom" is a song written and recorded by Paul McCartney in response to the September 11 attacks in 2001. McCartney was in New York City at the time of the
attacks and witnessed the event while sitting in a plane parked on the tarmac at New York's John F. Kennedy Airport.
</item 50>
=== END ITEM id=b8132e219fc2d79d ===

=== ITEM id=f1180d44880a4579 ===
Gold sentences and facts:
Sentence 0: A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
  Fact 0.0: A Day in the Life is an album by Jane Siberry, released in 1997.
  Fact 0.1: A Day in the Life was the second release on Jane Siberry's own Sheeba Records label.
  Fact 0.2: Jane Siberry left Reprise before the release of A Day in the Life on Sheeba Records.
Sentence 1: Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI Records in 2006.
  Fact 1.0: Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto.
  Fact 1.1: Gavin Bradley has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry.
  Fact 1.2: Gavin Bradley's work fuses acoustic and electronic elements.
  Fact 1.3: Gavin Bradley's work is identifiable by its signature "warm" piano sound.
  Fact 1.4: Gavin Bradley's work features live strings mixed with filtered synthesizers and other electronic manipulations.
  Fact 1.5: Besides production, Gavin Bradley is a solo recording artist.
  Fact 1.6: Gavin Bradley's debut album 'Deep Freeze' was released on UMI Records in 2006.
Sentence 2: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 2.0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 2.1: Casa Loma is now a historic house museum and landmark.
  Fact 2.2: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 2.3: The architect of Casa Loma was E. J. Lennox.
  Fact 2.4: E. J. Lennox designed several other city landmarks.
  Fact 2.5: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.

Retrieved items:
<item 1>
Because (Beatles song)
"Because" is a song written by John Lennon (credited to Lennon–McCartney) and recorded by the English rock band the Beatles. It was released on their 1969 album
"Abbey Road", immediately preceding the extended medley on side two of the record. It features a prominent three-part vocal harmony by Lennon, Paul McCartney,
and George Harrison, recorded three times to make nine voices in all.
</item 1>

<item 2>
Lennon–McCartney
Lennon -- McCartney (sometimes McCartney -- Lennon) was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980)
and Paul McCartney (born 18 June 1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles
selling over 600 million records, tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which
the vast majority were recorded by the Beatles, forming the bulk of their catalogue.
</item 2>

<item 3>
In My Life
``In My Life ''is a song by the Beatles released on the 1965 album Rubber Soul, and credited to Lennon -- McCartney. The song originated with John Lennon, but
Paul McCartney and Lennon later disagreed over the extent of their respective contribution to that song, specifically the melody. George Martin contributed the
piano solo bridge. It is ranked 23rd on Rolling Stone's`` The 500 Greatest Songs of All Time'' as well as fifth on their list of the Beatles' 100 Greatest
Songs. The song placed second on CBC's 50 Tracks. Mojo magazine named it the best song of all time in 2000.
</item 3>

<item 4>
Anna (Go to Him)
John Lennon -- vocals, acoustic rhythm guitar Paul McCartney -- bass, backing vocals George Harrison -- lead guitar, backing vocals Ringo Starr -- drums
</item 4>

<item 5>
The Beatles
The Beatles were an English rock band formed in Liverpool in 1960. With members John Lennon, Paul McCartney, George Harrison and Ringo Starr, they became widely
regarded as the foremost and most influential act of the rock era. Rooted in skiffle, beat and 1950s rock and roll, the Beatles later experimented with several
musical styles, ranging from pop ballads and Indian music to psychedelia and hard rock, often incorporating classical elements and unconventional recording
techniques in innovative ways. In 1963 their enormous popularity first emerged as ``Beatlemania ''; as the group's music grew in sophistication, led by primary
songwriters Lennon and McCartney, the band were integral to pop music's development into an art form and came to be perceived as an embodiment of the ideals
shared by the counterculture of the 1960s.
</item 5>

<item 6>
Let It Be
The master take was recorded on 31 January 1969, as part of the ``Apple studio performance ''for the project. McCartney played Blüthner piano, Lennon played six
- string electric bass (replaced by McCartney's own bass part on the final version at the behest of George Martin), George Harrison and Ringo Starr assumed
their conventional roles, on guitar and drums respectively, and Billy Preston contributed on organ. This was one of two performances of`` Let It Be'' that day.
The first version, designated take 27 - A, would serve as the basis for all officially released versions of the song. The other version, take 27 - B, was
performed as part of the ``live studio performance '', along with`` Two of Us'' and ``The Long and Winding Road ''. This performance, in which Lennon and
Harrison harmonised with McCartney's lead vocal and Harrison contributed a subdued guitar solo, can be seen in the film Let It Be.
</item 6>

<item 7>
A Day in the Life (Jane Siberry album)
A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
</item 7>

<item 8>
You've Got to Hide Your Love Away
``You've Got to Hide Your Love Away ''is a song by English rock band the Beatles. It was written and sung by John Lennon (credited to Lennon -- McCartney) and
released on the album Help! in August 1965.
</item 8>

<item 9>
I Saw Her Standing There
Paul McCartney -- lead vocals, bass, handclaps John Lennon -- rhythm guitar, harmony vocals, handclaps George Harrison -- lead guitar, handclaps Ringo Starr --
drums, handclaps
</item 9>

<item 10>
Lennon–McCartney
Lennon -- McCartney was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980) and Paul McCartney (born 18 June
1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles selling over 600 million records,
tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which the vast majority were recorded by
the Beatles, forming the bulk of their catalogue.
</item 10>
=== END ITEM id=f1180d44880a4579 ===

=== ITEM id=e96ff90f78fea285 ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther's polemics against his Roman Catholic opponents over issues concerning Mary and the saints were harsh.
  Fact 0.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils despite his polemics.
  Fact 0.2: Theologians appear to agree that Luther adhered to the dogmas of the church concerning Mary.
  Fact 0.3: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 0.6: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 0.7: The Immaculate Conception was undefined in the Church at the time of Luther's later years.
  Fact 0.8: Others maintain that Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.9: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 0.10: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.11: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 0.12: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 0.13: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.14: Luther's views on the veneration of Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 0.15: Luther, while revering Mary, came to criticize the 'Papists' for blurring the line between high admiration of the grace of God wherever it is seen in a human being and religious service given to another creature.
  Fact 0.16: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 0.17: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death.
Sentence 1: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 1.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 1.1: Neighboring districts of Wittenberg are (from west clockwise) Anhalt-Bitterfeld.
  Fact 1.2: The district-free city of Dessau-Roßlau neighbors Wittenberg.
  Fact 1.3: The districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg neighbor Wittenberg.
  Fact 1.4: The district of Nordsachsen in the Free State of Saxony neighbors Wittenberg.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 2.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.2: Luther began by criticising the sale of indulgences.
  Fact 2.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.5: The Protestant Reformation incorporated doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.7: The core motivation behind these doctrinal changes was theological.
  Fact 2.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.9: Another factor in the Reformation was the Western Schism, which eroded loyalty to the Papacy.
  Fact 2.10: Another factor in the Reformation was the perceived corruption of the Roman Curia.
  Fact 2.11: Another factor in the Reformation was the impact of humanism.
  Fact 2.12: Another factor in the Reformation was the new learning of the Renaissance that questioned much traditional thought.
Sentence 3: Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
  Fact 3.0: Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church.
  Fact 3.1: Jesus Y. Varela became the Bishop Emeritus of the Roman Catholic Diocese of Sorsogon on his retirement on April 16, 2003.
  Fact 3.2: Jesus Y. Varela was appointed bishop of Sorsogon on November 27, 1980.
  Fact 3.3: Prior to becoming bishop of Sorsogon, Jesus Y. Varela served as the first ever sitting Bishop of the then Diocese of Ozamiz.
  Fact 3.4: Jesus Y. Varela served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga.
  Fact 3.5: Jesus Y. Varela served as titular Bishop of Tatilti.

Retrieved items:
<item 1>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 1>

<item 2>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 2>

<item 3>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 3>

<item 4>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 4>

<item 5>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 5>

<item 6>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 6>

<item 7>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 7>

<item 8>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 8>

<item 9>
El Valle del Espíritu Santo
El Valle del Espíritu Santo is a village near Porlamar, in the Nueva Esparta state of Venezuela. Founded as the capital of the island in 1529, El Valle del
Espíritu Santo is just north of Porlamar. It is the birth town of Santiago Mariño and his sister, Concepción Mariño, as well as where the patron of the island,
the Virgin of El Valle appeared. In the village there is a has a pink-and-white church (see below) honoring the Virgen del Valle. Visitors go to the village all
year-round, but especially on her feast day in early September.
</item 9>

<item 10>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 10>
=== END ITEM id=e96ff90f78fea285 ===

=== ITEM id=bb9857f230464c29 ===
Gold sentences and facts:
Sentence 0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 0.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure.
  Fact 0.1: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution.
  Fact 0.2: The United States Constitution states: 'Each House may determine the rules of its proceedings.'
Sentence 1: Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office. The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
  Fact 1.0: Truman was Vice President under President Franklin D. Roosevelt.
  Fact 1.1: Truman was thrust into the presidency following Roosevelt's death.
  Fact 1.2: Truman did not garner the same support as the deceased president.
  Fact 1.3: Democrats had controlled Congress since 1931, for 16 years.
  Fact 1.4: Roosevelt had been elected to a record four terms in office.
  Fact 1.5: The 1946 election resulted in Republicans picking up 55 seats to win majority control.
  Fact 1.6: Joseph William Martin, Jr., Republican of Massachusetts, became Speaker of the House.
  Fact 1.7: Joseph William Martin, Jr. exchanged places with Sam Rayburn, Democrat of Texas.
  Fact 1.8: Sam Rayburn became the new Minority Leader.
  Fact 1.9: The Democratic defeat was the largest since they were trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
Sentence 2: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 2.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 2.1: The Republicans had not controlled the Senate since January 2007.
  Fact 2.2: The Republicans needed a net gain of at least six seats to obtain a majority.
  Fact 2.3: The Republicans held all of their seats.
  Fact 2.4: The Republicans gained nine Democratic-held seats.
  Fact 2.5: Republicans defeated five Democratic incumbents.

Retrieved items:
<item 1>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 1>

<item 2>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 2>

<item 3>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 3>

<item 4>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 4>

<item 5>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 5>

<item 6>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 6>

<item 7>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 7>

<item 8>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 8>

<item 9>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 9>

<item 10>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 10>
=== END ITEM id=bb9857f230464c29 ===
