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

=== ITEM id=b0a7edfb41727ba4 ===
Gold sentences and facts:
Sentence 0: In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his different experiences all together in different verses.
  Fact 0.0: Jay-Z gave an interview with Bill Maher.
  Fact 0.1: In the interview, Jay-Z stated that the song was actually inspired by three different relationships Jay-Z had in the past.
  Fact 0.2: Jay-Z wrote about his different experiences together in different verses of the song.
Sentence 1: Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable", and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther (2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce (2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies (Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by its experimental production and exploration of darker themes.
  Fact 1.0: Destiny's Child disbanded in June 2005.
  Fact 1.1: Following the disbandment of Destiny's Child in June 2005, Beyoncé released her second solo album, B'Day, in 2006.
  Fact 1.2: Beyoncé's album B'Day contained the hits 'Déjà Vu', 'Irreplaceable', and 'Beautiful Liar'.
  Fact 1.3: Beyoncé also ventured into acting.
  Fact 1.4: Beyoncé received a Golden Globe nomination for her performance in Dreamgirls (2006).
  Fact 1.5: Beyoncé had a starring role in The Pink Panther (2006).
  Fact 1.6: Beyoncé had a starring role in Obsessed (2009).
  Fact 1.7: Beyoncé's marriage to rapper Jay Z influenced her third album, I Am... Sasha Fierce (2008).
  Fact 1.8: Beyoncé's portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce (2008).
  Fact 1.9: The album I Am... Sasha Fierce (2008) saw the birth of Beyoncé's alter-ego Sasha Fierce.
  Fact 1.10: I Am... Sasha Fierce earned a record-setting six Grammy Awards in 2010.
  Fact 1.11: The six Grammy Awards won by I Am... Sasha Fierce included Song of the Year for 'Single Ladies (Put a Ring on It)'.
  Fact 1.12: Beyoncé took a hiatus from music in 2010.
  Fact 1.13: Beyoncé took over management of her career in 2010.
  Fact 1.14: Beyoncé's fourth album, 4 (2011), was subsequently mellower in tone.
  Fact 1.15: Beyoncé's fourth album, 4 (2011), explored 1970s funk, 1980s pop, and 1990s soul.
  Fact 1.16: Beyoncé's fifth studio album, Beyoncé (2013), was critically acclaimed.
  Fact 1.17: Beyoncé (2013) was distinguished from previous releases by its experimental production.
  Fact 1.18: Beyoncé (2013) was distinguished from previous releases by its exploration of darker themes.

Retrieved items:
<item 1>
Good Love (Sheek Louch song)
"Good Love" is a song by American rapper Sheek Louch, released as the first single from his third album "Silverback Gorilla" (2008). The song samples "Tonight
Is The Night" by Betty Wright and was produced by Red Spyda. The song is about him touring and meeting different women but all he is really looking for is "Good
Love". The song was ranked #30 on the www.about.com "Top 100 Rap Songs of 2008".
</item 1>

<item 2>
I Guess I'll Have to Cry, Cry, Cry
"I Guess I'll Have to Cry, Cry, Cry" is a song written and performed by James Brown. Released as a single in 1968, it charted #15 R&B and #55 Pop. The Wailers
recorded a reggae version of the song under the title "My Cup" on their 1970 album "Soul Rebels".
</item 2>

<item 3>
Madonna (entertainer)
Madonna's Italian-Catholic background and her relationship with her parents are reflected in the album Like a Prayer. It was an evocation of the impact religion
had on her career. Her video for the title track contains Catholic symbolism, such as the stigmata. During The Virgin Tour, she wore a rosary and prayed with it
in the music video for "La Isla Bonita". The "Open Your Heart" video sees her boss scolding her in the Italian language. On the Who's That Girl World Tour, she
dedicated the song "Papa Don't Preach" to Pope John Paul II.
</item 3>

<item 4>
Just the Two of Us (Grover Washington Jr. song)
``Just the Two of Us ''Single by Grover Washington Jr. & Bill Withers from the album Winelight B - side`` Make Me a Memory (Sad Samba)'' Released February 1981
Recorded 1980 Genre R&B jazz Length 7: 23 (album version) 3: 58 (7 ''edit) Label Elektra Records Songwriter (s) Bill Withers, Ralph MacDonald, William Salter
Producer (s) Grover Washington Jr., Ralph MacDonald Grover Washington Jr. singles chronology ``Winelight'' (1980)`` Just the Two of Us ''(1981) ``Be Mine
(Tonight)'' (1982)`` Winelight ''(1980) ``Just the Two of Us'' (1981)`` Be Mine (Tonight) ''(1982)
</item 4>

<item 5>
What Kind of Love
"What Kind of Love" is a song co-written and recorded by American country music artist Rodney Crowell. It was released in June 1992 as the second single from
the album "Life Is Messy". The song reached number 11 on the U.S. "Billboard" Hot Country Singles & Tracks chart and peaked at number 2 on the "RPM" Country
Tracks in Canada.
</item 5>

<item 6>
Song Cry
In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his
different experiences all together in different verses.
</item 6>

<item 7>
Roberta Flack
On her own, Flack scored her second # 1 hit in 1973, ``Killing Me Softly with His Song ''written by Charles Fox and Norman Gimbel, and originally performed by
Lori Lieberman. It was awarded both Record of the Year and Best Pop Vocal Performance, Female at the 1974 Grammy Awards. Its parent album was Flack's biggest -
selling disc, eventually earning double platinum certification. In 1974, Flack released`` Feel Like Makin 'Love,'' which became her third and final # 1 hit to
date on the Hot 100. That same year, Flack sang the lead on a Sherman Brothers song called ``Freedom '', which featured prominently at the opening and closing
of the movie Huckleberry Finn.
</item 7>

<item 8>
I Will Not Bow
"I Will Not Bow" is the first single by American rock band Breaking Benjamin's 2009 album "Dear Agony". It was featured in the ending credits of the Bruce
Willis film "Surrogates". The song was not written specifically for the film, but according to drummer Chad Szeliga, "Ben sent a few songs to our record label,
Hollywood Records," which is owned by Disney, who then decided they "wanted a Breaking Benjamin song for this movie." The song was also being used heavily on
MLB Network as lead-in and lead-out music during the 2010 MLB postseason.
</item 8>

<item 9>
Haven't Met You Yet
``Have n't Met You Yet ''is the first single from Canadian singer Michael Bublé's fourth album, Crazy Love, released on August 31, 2009. According to Bublé, the
single and its official music video are`` about everyone's dream of finding a relationship and love.'' Bublé co-wrote ``Have n't Met You Yet ''with Alan Chang
and Amy Foster - Gilles, and dedicated it to his then fiancée and now wife, Luisana Lopilato (who appears as his love interest in the music video).
</item 9>

<item 10>
I Saw Her Standing There
Paul McCartney -- lead vocals, bass, handclaps John Lennon -- rhythm guitar, harmony vocals, handclaps George Harrison -- lead guitar, handclaps Ringo Starr --
drums, handclaps
</item 10>

<item 11>
She Did It
"She Did It" is a song written and originally recorded by Eric Carmen in 1977. Carmen's single was a Top 40 hit on the "Billboard" Hot 100 chart, reaching
number 23. "She Did It" was covered in 1981 by actor and singer Michael Damian, who reached number 69 on the Hot 100 with his version.
</item 11>

<item 12>
Out of the Woods (song)
The accompanying music video directed by Joseph Kahn premiered on Dick Clark's New Year's Rockin 'Eve with Ryan Seacrest on ABC on December 31, 2015. It marked
Swift's and Kahn's fourth collaboration in 1989 following ``Blank Space '',`` Bad Blood'' and ``Wildest Dreams ''. The video was filmed on location in New
Zealand in the mountains of Queenstown and on Bethells Beach. During the filming, a severe storm struck, causing trees to fall around them. After evacuating,
filming resumed a week later.
</item 12>

<item 13>
Beyoncé
Beyoncé's music is generally R&B, but she also incorporates pop, soul and funk into her songs. 4 demonstrated Beyoncé's exploration of 90s-style R&B, as well as
further use of soul and hip hop than compared to previous releases. While she almost exclusively releases English songs, Beyoncé recorded several Spanish songs
for Irreemplazable (re-recordings of songs from B'Day for a Spanish-language audience), and the re-release of B'Day. To record these, Beyoncé was coached
phonetically by American record producer Rudy Perez.
</item 13>

<item 14>
Pure BS
Pure BS is the fourth studio album by American country music artist Blake Shelton, released in 2007 on Warner Bros. Records Nashville. It produced the singles
"Don't Make Me" and "The More I Drink". The album was re-released in 2008 with three bonus tracks, one of which — a cover of Michael Bublé's "Home" — was
released as a single, becoming Shelton's fourth Number One country hit. Of the eleven tracks, Shelton co-wrote three. The album has been certified Gold by RIAA.
</item 14>

<item 15>
Lazy Love
"Lazy Love" is a song by American recording artist Ne-Yo, premiere online on May 14, 2012. It officially impacted Urban radio on May 29, 2012 and was released
on June 12, 2012 by Motown Records for purchase as a digital download. It is the first single from his album "R.E.D." The music video for the song premiered on
June 11, 2012. The song peaked at #25 on the "Billboard" Hot R&B/Hip Hop Songs chart. The music video was directed by Diane Martel.
</item 15>

<item 16>
The Broadway Album
The Broadway Album is the twenty-fourth studio album by director, composer, actress and singer Barbra Streisand, released by Columbia Records on November 5,
1985. Consisting mainly of classic show tunes, the album marked a major shift in Streisand's career. She had spent ten years appearing in musicals and singing
standards on her albums in the 1960s. Beginning with the album "Stoney End" in 1971 and ending with the album "Emotion" in 1984, Streisand sang mostly rock,
pop, folk, and disco-oriented songs for Columbia records. Noted Broadway composer Stephen Sondheim personally penned additional lyrics for the songs "Putting It
Together" and "Send in the Clowns" on request of the singer. The album, originally released on the Columbia label and subsequently re-released by Columbia and
Sony Records, was a critical and commercial success. First certified gold by the RIAA on January 13, 1986, it reached four times platinum on January 31, 1995.
</item 16>

<item 17>
Big Blue Note
"Big Blue Note" is a song co-written and recorded by American country music artist Toby Keith. It was released in September 2005 as the third and final single
from Keith's album "Honkytonk University". It peaked at number 5 on the United States country charts. Partway through the single's release, DreamWorks Records
closed its country division, so Keith promoted the album via his own label, Show Dog Nashville. Keith wrote the song with Scotty Emerick.
</item 17>

<item 18>
Beyoncé
Beyoncé Giselle Knowles-Carter (/biːˈjɒnseɪ/ bee-YON-say) (born September 4, 1981) is an American singer, songwriter, record producer and actress. Born and
raised in Houston, Texas, she performed in various singing and dancing competitions as a child, and rose to fame in the late 1990s as lead singer of R&B
girl-group Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best-selling girl groups of all time. Their hiatus saw
the release of Beyoncé's debut album, Dangerously in Love (2003), which established her as a solo artist worldwide, earned five Grammy Awards and featured the
Billboard Hot 100 number-one singles "Crazy in Love" and "Baby Boy".
</item 18>

<item 19>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 19>

<item 20>
Body Talk Pt. 2
Body Talk Pt. 2 is the sixth studio album by Swedish recording artist Robyn. It was released on 6 September 2010, by Konichiwa Records. The album is the second
part of the "Body Talk" trilogy, which consists of three mini-albums, all released during 2010. Robyn started working on songs for the album when "Body Talk Pt.
1" (2010) was still in development, and she collaborated with Klas Åhlund, Kleerup, Savage Skulls, Diplo, Snoop Dogg and Niggaracci. Musically, the songs on
"Body Talk Pt. 2" are upbeat and a mixture between electro, house, hip hop and disco.
</item 20>

<item 21>
I'll Cry If I Want To
I'll Cry If I Want To was the debut album of Lesley Gore. The album included her hit singles ``It's My Party ''and its follow - up,`` Judy's Turn to Cry''. The
album was rushed out after ``It's My Party ''became a big hit, and the songs are mostly about crying, linking to the hit single's first line`` It's my party and
I'll cry if I want to'', incorporating songs with titles such as ``Cry '',`` Just Let Me Cry'' and ``Cry and You Cry Alone ''. Besides the hit singles, the
album included pop standards such as`` Misty'', ``Cry Me a River ''and`` What Kind of Fool Am I?''. The album reached # 24 on the Billboard 200. Edsel Records
released the album on Compact Disc in 2000 in combination with Gore's second album, Lesley Gore Sings of Mixed - Up Hearts. The album was named the 181st best
album of the 1960s by Pitchfork.
</item 21>

<item 22>
I Belong to Me
"I Belong to Me" is a song by American recording artist Jessica Simpson from her fifth studio album, "A Public Affair". The song was written by Diane Warren and
produced by Stargate. It was released on September 26, 2006 by Epic Records, as the second single from the album. Originally the song was not included in the
standard version of the album, but was released in a version of Walmart as a bonus track. The lyrics of "I Belong to Me" is constructed in verse-chorus format
and focuses on the dissatisfaction of love.
</item 22>

<item 23>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 23>

<item 24>
Beyoncé
The feminism and female empowerment themes on Beyoncé's second solo album B'Day were inspired by her role in Dreamgirls and by singer Josephine Baker. Beyoncé
paid homage to Baker by performing "Déjà Vu" at the 2006 Fashion Rocks concert wearing Baker's trademark mini-hula skirt embellished with fake bananas.
Beyoncé's third solo album I Am... Sasha Fierce was inspired by Jay Z and especially by Etta James, whose "boldness" inspired Beyoncé to explore other musical
genres and styles. Her fourth solo album, 4, was inspired by Fela Kuti, 1990s R&B, Earth, Wind & Fire, DeBarge, Lionel Richie, Teena Marie with additional
influences by The Jackson 5, New Edition, Adele, Florence and the Machine, and Prince.
</item 24>

<item 25>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 25>

<item 26>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 26>

<item 27>
Destiny's Child
Destiny's Child was an American girl group whose final and best - known line - up comprised Beyoncé Knowles, Kelly Rowland, and Michelle Williams. Formed in
1997 in Houston, Texas, Destiny's Child members began their musical career as Girl's Tyme, formed in 1990, comprising Knowles, Rowland, LaTavia Roberson, and
LeToya Luckett among others. After years of limited success, the quartet were signed in 1997 to Columbia Records and Music World Entertainment as Destiny's
Child. Destiny's Child was launched into mainstream recognition following the release of their best - selling second album, The Writing's on the Wall (1999),
which contained the number - one singles ``Bills, Bills, Bills ''and`` Say My Name''. Despite critical and commercial success, the group was plagued by internal
conflict and legal turmoil, as Roberson and Luckett attempted to split from the group's manager Mathew Knowles, citing favoritism of Knowles and Rowland.
</item 27>

<item 28>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 28>

<item 29>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 29>

<item 30>
Empire State of Mind
The song originally featured Hunte on the hook, but when Hunte and Sewell-Ulepic were asked if they thought anyone else would be more appropriate for the
chorus, Hunte suggested Keys. Mary J. Blige was also considered for the part, but Keys was chosen after Jay-Z heard the song's piano loop. "Empire State of
Mind" contains songwriting contributions from Keys and Shux. The song was described by critics as an "orchestral rap ballad" with "crashing piano chords" and a
"soaring" hook. It contains references to various locations in New York and its famous residents, while describing the city's essence. Profanity is present
throughout the song and, although it is usually included during live performances, it was omitted during the performance at Game 2 of the 2009 World Series.
</item 30>

<item 31>
Hey Jude
``Hey Jude ''is a song by the English rock band the Beatles, written by Paul McCartney and credited to Lennon -- McCartney. The ballad evolved from`` Hey
Jules'', a song McCartney wrote to comfort John Lennon's son, Julian, during his parents' divorce. ``Hey Jude ''begins with a verse - bridge structure
incorporating McCartney's vocal performance and piano accompaniment; further instrumentation is added as the song progresses. After the fourth verse, the song
shifts to a fade - out coda that lasts for more than four minutes.
</item 31>

<item 32>
Love King
Love King is the third studio album by American recording artist and producer The-Dream, released June 29, 2010, on Radio Killa Records with distribution by Def
Jam Recordings. He produced the album with Christopher "Tricky" Stewart and Los Da Mystro. It expands on the suite-like production style and lyrical themes of
The-Dream's previous albums. His lyrics are characterized by arrogance and swagger, and deal with traditional R&B themes such as love, sex, money, and
infidelity. "Love King" has been noted by music writers for its layered musical elements and detailed production.
</item 32>

<item 33>
She's a Rainbow
``She's a Rainbow ''Single by the Rolling Stones from the album Their Satanic Majesties Request B - side`` 2000 Light Years from Home'' Released November 1967
(1967 - 11) (US single) 8 December 1967 (UK album) Format 7 - inch single Recorded 16 May 1967 Studio Olympic,
</item 33>

<item 34>
Madonna (entertainer)
Madonna was criticized for her performance of "Like a Virgin" at the first 1984 MTV Video Music Awards (VMA). She appeared on stage atop a giant wedding cake,
wearing a wedding dress and white gloves. The performance is noted by MTV as an iconic moment in VMA history. In later years, Madonna commented that she was
terrified of the performance. The next hit was "Material Girl" promoted by her video, a mimicry of Marilyn Monroe's performance of the song "Diamonds Are a
Girl's Best Friend" from the 1953 film Gentlemen Prefer Blondes. While filming this video, Madonna started dating actor Sean Penn. They married on her birthday
in 1985. Like a Virgin was certified diamond by the Recording Industry Association of America and sold more than 25 million copies worldwide. In February 1984,
according to the film director Sir Richard Attenborough, Madonna auditioned at the Royale Theatre on Broadway for a dance role in his movie version of A Chorus
Line using her birth-name of Ciccone, but he rejected her.
</item 34>

<item 35>
Talk to Me (Anita Baker song)
"Talk to Me" is a 1990 song by American recording artist Anita Baker. The song was released as the lead single in support of her "platinum" selling album,
"Compositions". "Talk to Me" became a top five R&B hit, peaking at number three on "Billboard's" Hot Black Singles and number four on Adult Contemporary Songs.
</item 35>

<item 36>
The Emancipation of Mimi
The Emancipation of Mimi is the tenth studio album by American singer and songwriter Mariah Carey, released through Island Records on April 12, 2005. "The
Emancipation of Mimi" was considered Carey's "comeback album" by critics and became her highest-selling release in the US in a decade. In composing the album,
the singer collaborated with many songwriters and producers throughout 2004, including Jermaine Dupri, Snoop Dogg, Twista, Nelly, Pharrell Williams, and James
"Big Jim" Wright, many of whom appeared as featured guests on select tracks.
</item 36>

<item 37>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 37>

<item 38>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 38>

<item 39>
Don't Wanna Fall in Love
``Do n't Wanna Fall in Love ''Single by Jane Child from the album Jane Child Released February 10, 1990 (USA) April 11, 1990 (UK) Format CD single Recorded 1988
- 1989 Genre R&B, synthpop, new jack swing Length 4: 07 Label Warner Bros. Songwriter (s) Jane Child Producer (s) Jane Child Jane Child singles chronology``
Welcome to the Real World'' (1990) ``Do n't Wanna Fall in Love ''(1990)`` Welcome to the Real World (reissue)'' (1990) ``Welcome to the Real World ''(1990)`` Do
n't Wanna Fall in Love'' (1990) ``Welcome to the Real World (reissue) ''(1990)
</item 39>

<item 40>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 40>

<item 41>
Stay (Black Stone Cherry song)
``Stay ''is a song by American rock band Black Stone Cherry, written by the band along with Joey Moi. Black Stone Cherry recorded it on their 2011 album Between
the Devil and the Deep Blue Sea, produced by Howard Benson.
</item 41>

<item 42>
...Baby One More Time (song)
It has been featured on all of her greatest hits and other compilation albums.
</item 42>

<item 43>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 43>

<item 44>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 44>

<item 45>
Back to Black
Back to Black is the second and final studio album by English singer and songwriter Amy Winehouse, released on 27 October 2006 by Island Records. Winehouse
predominantly based the album on her tumultuous relationship with then-ex-boyfriend and future husband Blake Fielder-Civil, who temporarily left her to pursue
his previous ex-girlfriend. Their short-lived separation spurred her to create an album that explores the themes of guilt, grief, infidelity and heartbreak in a
relationship.
</item 45>

<item 46>
Beyoncé
The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for
"Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The
Closer I Get to You" with Luther Vandross.
</item 46>

<item 47>
Pam Beesly
Jim and Pam marry early in the season, at Niagara Falls, during the highly anticipated, hour long episode, ``Niagara ''. The ending of the episode, in which
their co-workers dance down the aisle, is an imitation of a viral YouTube video -- JK Wedding Entrance Dance. Following the wedding, a multi-episode story arc
begins in which it is revealed that Michael hooked up with Pam's mother the night of the wedding. The two break up during`` Double Date'', an episode that ends
with Pam slapping Michael in response to his actions.
</item 47>

<item 48>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 48>

<item 49>
Beyoncé
Beyoncé's first solo recording was a feature on Jay - Z's ``'03 Bonnie & Clyde ''that was released in October 2002, peaking at number four on the U.S. Billboard
Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo
efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead
single,`` Crazy in Love'', featuring Jay - Z, became Beyoncé's first number - one single as a solo artist in the US. The single ``Baby Boy ''also reached number
one, and singles,`` Me, Myself and I'' and ``Naughty Girl '', both reached the top - five.
</item 49>

<item 50>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 50>

<item 51>
He Wasn't Man Enough
"He Wasn't Man Enough" is a song by American R&B recording artist and songwriter Toni Braxton and released by LaFace Records on March 7, 2000 as the lead single
from her third studio album, "The Heat" (2000). The song was produced by Rodney "Darkchild" Jerkins. "He Wasn't Man Enough" is an uptempo dance-pop and R&B
inspired song that differs in genre from Braxton's previous ballads.
</item 51>

<item 52>
Castle on the Hill
``Castle on the Hill ''Single by Ed Sheeran from the album ÷ Released 6 January 2017 (2017 - 01 - 06) Format Digital download Recorded 2016 Genre Folk - pop pop
rock Length 4: 21 Label Asylum Atlantic Songwriter (s) Ed Sheeran Benjamin Levin Producer (s) Ed Sheeran Benny Blanco Ed Sheeran singles chronology`` Lay It All
on Me'' (2015) ``Castle on the Hill ''(2017)`` Shape of You'' (2017) ``Lay It All on Me ''(2015)`` Castle on the Hill'' (2017) ``Shape of You ''(2017) Music
video`` Castle on the Hill'' on YouTube
</item 52>

<item 53>
Crying in the Rain
"Crying in the Rain" is a song written by Howard Greenfield and Carole King and originally recorded by The Everly Brothers. The single peaked at #6 on the U.S.
pop charts in 1962.
</item 53>

<item 54>
Beyoncé
Beyoncé has received numerous awards. As a solo artist she has sold over 15 million albums in the US, and over 118 million records worldwide (a further 60
million additionally with Destiny's Child), making her one of the best-selling music artists of all time. The Recording Industry Association of America (RIAA)
listed Beyoncé as the top certified artist of the 2000s, with a total of 64 certifications. Her songs "Crazy in Love", "Single Ladies (Put a Ring on It)",
"Halo", and "Irreplaceable" are some of the best-selling singles of all time worldwide. In 2009, The Observer named her the Artist of the Decade and Billboard
named her the Top Female Artist and Top Radio Songs Artist of the Decade. In 2010, Billboard named her in their "Top 50 R&B/Hip-Hop Artists of the Past 25
Years" list at number 15. In 2012 VH1 ranked her third on their list of the "100 Greatest Women in Music". Beyoncé was the first female artist to be honored
with the International Artist Award at the American Music Awards.
</item 54>

<item 55>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 55>

<item 56>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 56>

<item 57>
My Moment (Rebecca Black song)
"My Moment" is a song by American recording artist Rebecca Black. It is a self-empowerment follow-up song to her first single "Friday", addressed to the
"haters" who criticized her previous release. The song was written and produced by Brandon "Blue" Hamilton and Quinton Tolbert, and co-produced by Charlton
Pettus. It was released on the iTunes Store under the label RB Records as Black's second single on July 19, 2011. RB Records was established by Black herself,
after disputes over ownership and distribution of her previous single, "Friday".
</item 57>

<item 58>
Hannah Banana
``Hannah Banana ''was written by series regular Cherry Chevapravatdumrong and directed by John Holmquist, before the conclusion of the eighth production season.
Commenting on the original development of the episode, series creator and executive producer Seth MacFarlane stated,`` (The episode) was the result of our
ongoing desire to let the series stagnate, and kind of evolve things that may have run their course. There's only so many times you can do the Evil Monkey
jumping out of that closet, before the joke gets old, and I think often times there's a fear to mess with what works, and change things permanently. (...) We
literally retired the Evil Monkey in this episode, and got a great episode out of it, which was worth it, and kind of evolved the series in a way.'' Singer and
actress Candace Marie provided the voice of Miley Cyrus. Marie received the role when her producer alerted her of the audition, and she eventually received a
call from the Family Guy casting director a month later. Even though the episode mocked Cyrus, Marie did not think she would upset any of Cyrus' fans.
</item 58>

<item 59>
Victim of Romance
Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was
unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
</item 59>

<item 60>
Darlings (Kevin Drew album)
Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew. It was released on March 18, 2014.
</item 60>

<item 61>
...Baby One More Time (song)
"...Baby One More Time" was released on October 23, 1998 through Jive Records. It reached number one in at least 18 countries, including the United Kingdom,
where it earned double-platinum certification from the British Phonographic Industry (BPI) and became the country's best-selling song of 1999. The song is one
of the best-selling singles of all time, with over 10 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as a student
from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The music
video was later referenced in the music video of "If U Seek Amy" (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit while
wearing pink ribbons in her hair. In 2010, the music video for "...Baby One More Time" was voted the third most influential video in the history of pop music,
in a poll held by Jam!. In 2011, "...Baby One More Time" was voted by Billboard to be the best music video of the 1990s.
</item 61>

<item 62>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 62>

<item 63>
Hannah Banana
She added that she is a fan herself, and ``was very impressed by the way Family Guy developed the episode, ''and thought it was`` a huge compliment for them to
refer to Miley as the ``perfect popstar.'' ''After voicing Cyrus, Marie was called back to Family Guy to voice Meg's friend Beth for`` several upcoming
episodes.'' Marie described Beth as a girl that is ``rarely addressed in conversation but loves to chime in whenever she can. ''The song in the episode sung by
Cyrus was written by Chevapravatdumrong, and composed and performed by Family Guy composer Walter Murphy.
</item 63>

<item 64>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 64>

<item 65>
Love Hurts
The song was introduced in December 1960 as an album track on A Date with The Everly Brothers, but was never released as a single (A-side or B - side) by the
Everlys. The first hit version of the song was by Roy Orbison, who earned Australian radio play, hitting the Top Five of that country's singles charts in 1961.
A recording by Emmylou Harris and Gram Parsons was included on Parsons' posthumously released Grievous Angel album. After Parsons' 1973 death, Harris made the
song a staple of her repertoire, and has included it in her concert set lists from the 1970s to the present. Harris has since re-recorded the song twice.
</item 65>

<item 66>
That Wasn't Me
"That Wasn't Me" is a song by American recording artist Brandi Carlile. The song serves as the lead single off Carlile's fourth studio album, "Bear Creek".
</item 66>

<item 67>
Madonna (entertainer)
In 2012, Madonna performed at Super Bowl XLVI halftime show, visualized by Cirque Du Soleil and Jamie King and featured special guests LMFAO, Nicki Minaj,
M.I.A. and Cee Lo Green. It became the then most-watched Super Bowl halftime show in history with 114 million viewers, higher than the game itself. It was also
revealed that the singer had signed a three-album deal with Interscope Records, who would act as the distributor in partnership with her 360 deal with Live
Nation. Her twelfth studio album, MDNA, was released in March 2012 and saw collaboration with various producers, most notably with William Orbit again and
Martin Solveig. The album was well received by music critics, with Priya Elan from NME calling it "a ridiculously enjoyable romp", citing its "psychotic,
soul-bearing stuff" as "some of the most visceral stuff she's ever done." MDNA debuted at number one on the Billboard 200 and many other countries worldwide.
Madonna surpassed Elvis Presley's record for the most number-one album by a solo artist in the UK.
</item 67>

<item 68>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 68>

<item 69>
A Day in the Life (Jane Siberry album)
A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
</item 69>

<item 70>
Beyoncé
She has also received the Legend Award at the 2008 World Music Awards and the Billboard Millennium Award at the 2011 Billboard Music Awards.
</item 70>

<item 71>
The End (Beatles song)
All four Beatles have a solo in ``The End '', including a Ringo Starr drum solo. Starr disliked solos; he preferred to cater drumwork to whoever sang in a
particular performance. The take in which he performed the solo originally had guitar and tambourine accompaniment, but other instruments were muted during
mixing giving the effect of a drum solo. The additional instruments were restored for a remix on the Anthology 3 compilation album. The drum solo was also later
used at the beginning of`` Get Back'' on the 2006 album Love.
</item 71>

<item 72>
Madonna (entertainer)
Life with My Sister Madonna, a book by Madonna's brother Christopher, debuted at number two on The New York Times bestseller list. The book caused some friction
between Madonna and her brother, because of the unsolicited publication. Problems also arose between Madonna and Ritchie, with the media reporting that they
were on the verge of separation. Ultimately, Madonna filed for divorce from Ritchie, citing irreconcilable differences, which was finalized in December 2008.
She decided to adopt from Malawi. The country's High Court initially approved the adoption of Chifundo "Mercy" James; however, the application was rejected
because Madonna was not a resident of the country. Madonna appealed, and on June 12, 2009, the Supreme Court of Malawi granted Madonna the right to adopt Mercy
James. She also released Celebration, her third greatest-hits album and final release with Warner. It contained the new songs "Celebration" and "Revolver" along
with 34 hits spanning her career. Celebration reached number one in the UK, tying her with Elvis Presley as the solo act with most number one albums in the
British chart history.
</item 72>

<item 73>
Is She Really Going Out with Him?
``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater
commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
</item 73>

<item 74>
Michelle (song)
``Michelle ''is a love ballad by the Beatles, composed principally by Paul McCartney, with the middle eight co-written with John Lennon. It is featured on their
Rubber Soul album, released in December 1965. The song is unusual among Beatles recordings in that some of its lead vocals are in French, although`` Paperback
Writer'' contains the backing vocals ``Frère Jacques ''.`` Michelle'' won the Grammy Award for Song of the Year in 1967 and has since become one of the best
known and most often recorded of all Beatles songs.
</item 74>

<item 75>
Ring the Alarm
"Ring the Alarm" is a song recorded by American singer Beyoncé for her second studio album, "B'Day" (2006). It was written by Knowles, Kasseem "Swizz Beatz"
Dean and Sean Garrett. Columbia Records released "Ring the Alarm" as the second single from "B'Day" in the United States on October 17, 2006, while
"Irreplaceable" (2006) was serviced as the album's second international and third US single. The song's development was motivated by Knowles' role in the
Broadway musical adaptation "Dreamgirls" (2006). The cover art of "Ring the Alarm" proved controversial because Knowles used alligators during the photography
session. PETA declared that Knowles' posing with a baby alligator was arguably abusive to an animal.
</item 75>

<item 76>
The First Time Ever I Saw Your Face
``The First Time Ever I Saw Your Face ''is a 1957 folk song written by British political singer / songwriter Ewan MacColl for Peggy Seeger, who later became his
wife, to sing. At the time, the couple were lovers, although MacColl was married to someone else. Seeger sang the song when the duo performed in folk clubs
around Britain. During the 1960s, it was recorded by various folk singers and became a major international hit for Roberta Flack in 1972, winning the Grammy
Awards for Record and Song of the Year. Billboard ranked it as the No. 1 song of the year for 1972.
</item 76>

<item 77>
...Baby One More Time (song)
``... Baby One More Time ''was released on October 23, 1998 through Jive Records. It reached number one in every country it charted in, including the United
Kingdom, where it earned double - platinum certification from the British Phonographic Industry (BPI) and became the country's best - selling song of 1999. The
song is one of the best - selling singles of all time, with over 7 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as
a student from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The
music video was later referenced in the music video of`` If U Seek Amy'' (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit
while wearing pink ribbons in her hair. In 2010, the music video for ``... Baby One More Time ''was voted the third most influential video in the history of pop
music, in a poll held by Jam!.
</item 77>

<item 78>
Missing You (Diana Ross song)
``Missing You ''is a song performed by Diana Ross. The third single released (in 45 - rpm format) from her 1984 album Swept Away, the song had been written,
composed, and produced by Lionel Richie as a tribute to Marvin Gaye, who was murdered by his father earlier that year.
</item 78>

<item 79>
Beyoncé
A self-described "modern-day feminist", Beyoncé creates songs that are often characterized by themes of love, relationships, and monogamy, as well as female
sexuality and empowerment. On stage, her dynamic, highly choreographed performances have led to critics hailing her as one of the best entertainers in
contemporary popular music. Throughout a career spanning 19 years, she has sold over 118 million records as a solo artist, and a further 60 million with
Destiny's Child, making her one of the best-selling music artists of all time. She has won 20 Grammy Awards and is the most nominated woman in the award's
history. The Recording Industry Association of America recognized her as the Top Certified Artist in America during the 2000s decade. In 2009, Billboard named
her the Top Radio Songs Artist of the Decade, the Top Female Artist of the 2000s and their Artist of the Millennium in 2011. Time listed her among the 100 most
influential people in the world in 2013 and 2014. Forbes magazine also listed her as the most powerful female musician of 2015.
</item 79>

<item 80>
Joey (Concrete Blonde song)
``Joey ''is the ninth track from Concrete Blonde's third and most successful album Bloodletting. The song was released in 1990 and was written and sung by
Johnette Napolitano. One interpretation is that the song is about a photographer (Joey Mas) who is in love with alcohol. Napolitano mentioned in her book Rough
Mix that the song was written about her relationship with Marc Moreland of the band Wall of Voodoo (who would eventually die of kidney failure following a liver
transplant). The song was written in a cab on the way to a photo studio in Philadelphia; it was the last vocal recorded on the album due to Napolitano's
reluctance to record the lyrics, which were hard for her to deal with.
</item 80>

<item 81>
Grown Men Don't Cry
"Grown Men Don't Cry" is a song written by Tom Douglas and Steve Seskin and recorded by American country music artist Tim McGraw. It was released in April 2001
as the first single from McGraw's 2001 album "Set This Circus Down". The song reached number one on the US "Billboard" Hot Country Singles & Tracks (now Hot
Country Songs) chart and peaked at number 25 on the "Billboard" Hot 100.
</item 81>

<item 82>
Suga Mama
The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina
Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for
the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of
the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and
riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles
rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had
never previously been on mechanical bull.
</item 82>

<item 83>
We Got Hood Love
"We Got Hood Love" (or simply "Hood Love") is a song performed by American R&B recording artist Mary J. Blige and features American singer Trey Songz. It was
released as the third American (fourth overall) and last single from her ninth studio album, "Stronger with Each Tear". The song was originally sung with Blige
& Johnta Austin.
</item 83>

<item 84>
Licence to Kill (soundtrack)
``Licence to Kill ''-- Gladys Knight`` Wedding Party'' -- Ivory ``Dirty Love ''-- Tim Feehan`` Pam'' ``If You Asked Me To ''-- Patti LaBelle`` James & Felix on
Their Way to Church'' ``His Funny Valentine ''`` Sanchez Is in the Bahamas / Shark Fishing'' ``Ninja ''`` Licence Revoked''
</item 84>

<item 85>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 85>

<item 86>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 86>

<item 87>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 87>

<item 88>
I'm Gonna Love You Through It
``I'm Gonna Love You Through It ''is a song written by Ben Hayslip, Sonya Isaacs and Jimmy Yeary and recorded by American country music artist Martina McBride.
It was released in July 2011 as the second single from her album Eleven. On November 30, 2011, the song received a nomination at the 54th Grammy Awards for Best
Country Solo Performance.
</item 88>

<item 89>
Beyoncé
Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot
100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts.
The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy
in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me,
Myself and I" and "Naughty Girl", both reached the top-five.
</item 89>

<item 90>
Beyoncé
At the 57th Annual Grammy Awards in February 2015, Beyoncé was nominated for six awards, ultimately winning three: Best R&B Performance and Best R&B Song for
"Drunk in Love", and Best Surround Sound Album for Beyoncé. She was nominated for Album of the Year but the award was won by Beck for his Morning Phase album.
In August, the cover of the September issue of Vogue magazine was unveiled online, Beyoncé as the cover star, becoming the first African-American artist and
third African-American woman in general to cover the September issue. She headlined the 2015 Made in America festival in early September and also the Global
Citizen Festival later that month. Beyoncé made an uncredited featured appearance on the track "Hymn for the Weekend" by British rock band Coldplay, on their
seventh studio album A Head Full of Dreams (2015), which saw release in December. On January 7, 2016, Pepsi announced Beyoncé would perform alongside Coldplay
at Super Bowl 50 in February. Knowles has previously performed at four Super Bowl shows throughout her career, serving as the main headliner of the 47th Super
Bowl halftime show in 2013.
</item 90>

<item 91>
Super Bowl XLVII halftime show
The Super Bowl XLVII halftime show occurred on February 3, 2013 at the Mercedes - Benz Superdome in New Orleans as part of Super Bowl XLVII and featured
American entertainer Beyoncé with special guests Kelly Rowland and Michelle Williams from Destiny's Child. The show was produced by Ricky Kirshner and directed
by Hamish Hamilton. It received acclaim from music critics who commented that Beyoncé once more proved her abilities during live performances. It became the
then second most watched show in Super Bowl history by garnering 110.8 million viewers. The performance, and the stadium blackout that followed, generated more
than 299,000 tweets per minute, making it the then second most tweeted moment in the history of Twitter. This would be the first Pepsi sponsored halftime show
since Prince's performance in Super Bowl XLI.
</item 91>

<item 92>
Paint It Black
The song plays during the end credits of the films Full Metal Jacket and The Devil's Advocate. In TV, it was used as the opening theme song to the series Tour
of Duty and for the end credits to part five of The Vietnam War documentary series. It was featured in the Call of Duty: Black Ops III and The Mummy trailers.
The Pittsburgh Pirates of Major League Baseball use the song as part of their ``Black Out ''promotions. An orchestral arrangement of the song has been used in
multiple episodes of the TV series Westworld. R&B singer Ciara would later cover the song for the soundtrack of the 2015 film The Last Witch Hunter.
</item 92>

<item 93>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 93>

<item 94>
My Father's Eyes (song)
The song is inspired by the fact that Clapton never met his father, who died in 1985. Describing how Clapton wishes he knew his father, ``My Father's Eyes
''also refers to Clapton's son Conor, who died at age four after falling from an apartment window.`` In it I tried to describe the parallel between looking in
the eyes of my son, and the eyes of the father that I never met, through the chain of our blood'', said Clapton in his autobiography.
</item 94>

<item 95>
I'll Cry If I Want To
I'll Cry If I Want To was the debut album of Lesley Gore. The album included her hit singles "It's My Party" and its follow-up, "Judy's Turn to Cry". The album
was rushed out after "It's My Party" became a big hit, and the songs are mostly about crying, linking to the hit single's first line "It's my party and I'll cry
if I want to", incorporating songs with titles such as "Cry", "Just Let Me Cry" and "Cry and You Cry Alone". Besides the hit singles, the album included pop
standards such as "Misty", "Cry Me a River" and "What Kind of Fool Am I?". The album reached #24 on the "Billboard" 200. Edsel Records released the album on
Compact Disc in 2000 in combination with Gore's second album, "Lesley Gore Sings of Mixed-Up Hearts". The album was named the 181st best album of the 1960s by
"Pitchfork".
</item 95>

<item 96>
Because (Beatles song)
"Because" is a song written by John Lennon (credited to Lennon–McCartney) and recorded by the English rock band the Beatles. It was released on their 1969 album
"Abbey Road", immediately preceding the extended medley on side two of the record. It features a prominent three-part vocal harmony by Lennon, Paul McCartney,
and George Harrison, recorded three times to make nine voices in all.
</item 96>

<item 97>
...Baby One More Time (song)
In 2011,``... Baby One More Time'' was voted the best music video of the 1990s. It has been featured on all of her greatest hits and other compilation albums.
</item 97>

<item 98>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 98>

<item 99>
Talk to Me (Kiss song)
"Talk to Me" is a song by American hard rock band Kiss, released in 1980 on their eighth studio album "Unmasked". The song, never released as a single in the
US, was released as a single worldwide on November 1, 1980. The song broke the top 40 in several countries, reaching the highest position in Switzerland, at
#10. "Talk to Me" was played only when Ace Frehley was a member of the band.
</item 99>

<item 100>
Cups (song)
``Cups ''is a version of the 1931 Carter Family song`` When I'm Gone'', usually performed a cappella with a cup used to provide percussion, as in the cup game.
It was first performed this way in a YouTube video by Lulu and The Lampshades in 2009 (under the title ``You're Gonna Miss Me ''). Composition of the song is
credited to A.P. Carter and Luisa Gerstein of Lulu and the Lampshades.
</item 100>
=== END ITEM id=b0a7edfb41727ba4 ===
