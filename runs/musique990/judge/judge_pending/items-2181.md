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

=== ITEM id=5a5dec4babdcbde5 ===
Gold sentences and facts:
Sentence 0: Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me, Myself and I" and "Naughty Girl", both reached the top-five. The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for "Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The Closer I Get to You" with Luther Vandross.
  Fact 0.0: Beyoncé's first solo recording was a feature on Jay Z's '03 Bonnie & Clyde.
  Fact 0.1: That feature was released in October 2002.
  Fact 0.2: That feature peaked at number four on the U.S. Billboard Hot 100 chart.
  Fact 0.3: Beyoncé's first solo album, Dangerously in Love, was released on June 24, 2003.
  Fact 0.4: Dangerously in Love was released after Michelle Williams and Kelly Rowland had released their solo efforts.
  Fact 0.5: Dangerously in Love sold 317,000 copies in its first week.
  Fact 0.6: Dangerously in Love debuted atop the Billboard 200.
  Fact 0.7: Dangerously in Love has since sold 11 million copies worldwide.
  Fact 0.8: The album's lead single, 'Crazy in Love', featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US.
  Fact 0.9: The single 'Baby Boy' also reached number one.
  Fact 0.10: The singles 'Me, Myself and I' and 'Naughty Girl' both reached the top five.
  Fact 0.11: The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards.
  Fact 0.12: The five awards were Best Contemporary R&B Album.
  Fact 0.13: The five awards included Best Female R&B Vocal Performance for 'Dangerously in Love 2'.
  Fact 0.14: The five awards included Best R&B Song and Best Rap/Sung Collaboration for 'Crazy in Love'.
  Fact 0.15: The five awards included Best R&B Performance by a Duo or Group with Vocals for 'The Closer I Get to You' with Luther Vandross.
Sentence 1: In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his different experiences all together in different verses.
  Fact 1.0: In an interview with Bill Maher, Jay-Z stated that this song was inspired by three different relationships he had in the past.
  Fact 1.1: Jay-Z stated that he wrote about his different experiences all together in different verses.

Retrieved items:
<item 1>
I'll Cry If I Want To
I'll Cry If I Want To was the debut album of Lesley Gore. The album included her hit singles ``It's My Party ''and its follow - up,`` Judy's Turn to Cry''. The
album was rushed out after ``It's My Party ''became a big hit, and the songs are mostly about crying, linking to the hit single's first line`` It's my party and
I'll cry if I want to'', incorporating songs with titles such as ``Cry '',`` Just Let Me Cry'' and ``Cry and You Cry Alone ''. Besides the hit singles, the
album included pop standards such as`` Misty'', ``Cry Me a River ''and`` What Kind of Fool Am I?''. The album reached # 24 on the Billboard 200. Edsel Records
released the album on Compact Disc in 2000 in combination with Gore's second album, Lesley Gore Sings of Mixed - Up Hearts. The album was named the 181st best
album of the 1960s by Pitchfork.
</item 1>

<item 2>
Beyoncé
At the 57th Annual Grammy Awards in February 2015, Beyoncé was nominated for six awards, ultimately winning three: Best R&B Performance and Best R&B Song for
"Drunk in Love", and Best Surround Sound Album for Beyoncé. She was nominated for Album of the Year but the award was won by Beck for his Morning Phase album.
In August, the cover of the September issue of Vogue magazine was unveiled online, Beyoncé as the cover star, becoming the first African-American artist and
third African-American woman in general to cover the September issue. She headlined the 2015 Made in America festival in early September and also the Global
Citizen Festival later that month. Beyoncé made an uncredited featured appearance on the track "Hymn for the Weekend" by British rock band Coldplay, on their
seventh studio album A Head Full of Dreams (2015), which saw release in December. On January 7, 2016, Pepsi announced Beyoncé would perform alongside Coldplay
at Super Bowl 50 in February. Knowles has previously performed at four Super Bowl shows throughout her career, serving as the main headliner of the 47th Super
Bowl halftime show in 2013.
</item 2>

<item 3>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 3>

<item 4>
Ring the Alarm
"Ring the Alarm" is a song recorded by American singer Beyoncé for her second studio album, "B'Day" (2006). It was written by Knowles, Kasseem "Swizz Beatz"
Dean and Sean Garrett. Columbia Records released "Ring the Alarm" as the second single from "B'Day" in the United States on October 17, 2006, while
"Irreplaceable" (2006) was serviced as the album's second international and third US single. The song's development was motivated by Knowles' role in the
Broadway musical adaptation "Dreamgirls" (2006). The cover art of "Ring the Alarm" proved controversial because Knowles used alligators during the photography
session. PETA declared that Knowles' posing with a baby alligator was arguably abusive to an animal.
</item 4>

<item 5>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 5>

<item 6>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 6>

<item 7>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 7>

<item 8>
I'll Cry If I Want To
I'll Cry If I Want To was the debut album of Lesley Gore. The album included her hit singles "It's My Party" and its follow-up, "Judy's Turn to Cry". The album
was rushed out after "It's My Party" became a big hit, and the songs are mostly about crying, linking to the hit single's first line "It's my party and I'll cry
if I want to", incorporating songs with titles such as "Cry", "Just Let Me Cry" and "Cry and You Cry Alone". Besides the hit singles, the album included pop
standards such as "Misty", "Cry Me a River" and "What Kind of Fool Am I?". The album reached #24 on the "Billboard" 200. Edsel Records released the album on
Compact Disc in 2000 in combination with Gore's second album, "Lesley Gore Sings of Mixed-Up Hearts". The album was named the 181st best album of the 1960s by
"Pitchfork".
</item 8>

<item 9>
Beyoncé
Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot
100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts.
The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy
in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me,
Myself and I" and "Naughty Girl", both reached the top-five.
</item 9>

<item 10>
Beyoncé
Beyoncé has received numerous awards. As a solo artist she has sold over 15 million albums in the US, and over 118 million records worldwide (a further 60
million additionally with Destiny's Child), making her one of the best-selling music artists of all time. The Recording Industry Association of America (RIAA)
listed Beyoncé as the top certified artist of the 2000s, with a total of 64 certifications. Her songs "Crazy in Love", "Single Ladies (Put a Ring on It)",
"Halo", and "Irreplaceable" are some of the best-selling singles of all time worldwide. In 2009, The Observer named her the Artist of the Decade and Billboard
named her the Top Female Artist and Top Radio Songs Artist of the Decade. In 2010, Billboard named her in their "Top 50 R&B/Hip-Hop Artists of the Past 25
Years" list at number 15. In 2012 VH1 ranked her third on their list of the "100 Greatest Women in Music". Beyoncé was the first female artist to be honored
with the International Artist Award at the American Music Awards.
</item 10>

<item 11>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 11>

<item 12>
Beyoncé
Beyoncé Giselle Knowles-Carter (/biːˈjɒnseɪ/ bee-YON-say) (born September 4, 1981) is an American singer, songwriter, record producer and actress. Born and
raised in Houston, Texas, she performed in various singing and dancing competitions as a child, and rose to fame in the late 1990s as lead singer of R&B
girl-group Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best-selling girl groups of all time. Their hiatus saw
the release of Beyoncé's debut album, Dangerously in Love (2003), which established her as a solo artist worldwide, earned five Grammy Awards and featured the
Billboard Hot 100 number-one singles "Crazy in Love" and "Baby Boy".
</item 12>

<item 13>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 13>

<item 14>
Song Cry
In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his
different experiences all together in different verses.
</item 14>

<item 15>
Super Bowl XLVII halftime show
The Super Bowl XLVII halftime show occurred on February 3, 2013 at the Mercedes - Benz Superdome in New Orleans as part of Super Bowl XLVII and featured
American entertainer Beyoncé with special guests Kelly Rowland and Michelle Williams from Destiny's Child. The show was produced by Ricky Kirshner and directed
by Hamish Hamilton. It received acclaim from music critics who commented that Beyoncé once more proved her abilities during live performances. It became the
then second most watched show in Super Bowl history by garnering 110.8 million viewers. The performance, and the stadium blackout that followed, generated more
than 299,000 tweets per minute, making it the then second most tweeted moment in the history of Twitter. This would be the first Pepsi sponsored halftime show
since Prince's performance in Super Bowl XLI.
</item 15>

<item 16>
Beyoncé
Beyoncé's music is generally R&B, but she also incorporates pop, soul and funk into her songs. 4 demonstrated Beyoncé's exploration of 90s-style R&B, as well as
further use of soul and hip hop than compared to previous releases. While she almost exclusively releases English songs, Beyoncé recorded several Spanish songs
for Irreemplazable (re-recordings of songs from B'Day for a Spanish-language audience), and the re-release of B'Day. To record these, Beyoncé was coached
phonetically by American record producer Rudy Perez.
</item 16>

<item 17>
Beyoncé
The feminism and female empowerment themes on Beyoncé's second solo album B'Day were inspired by her role in Dreamgirls and by singer Josephine Baker. Beyoncé
paid homage to Baker by performing "Déjà Vu" at the 2006 Fashion Rocks concert wearing Baker's trademark mini-hula skirt embellished with fake bananas.
Beyoncé's third solo album I Am... Sasha Fierce was inspired by Jay Z and especially by Etta James, whose "boldness" inspired Beyoncé to explore other musical
genres and styles. Her fourth solo album, 4, was inspired by Fela Kuti, 1990s R&B, Earth, Wind & Fire, DeBarge, Lionel Richie, Teena Marie with additional
influences by The Jackson 5, New Edition, Adele, Florence and the Machine, and Prince.
</item 17>

<item 18>
Beyoncé
The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for
"Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The
Closer I Get to You" with Luther Vandross.
</item 18>

<item 19>
Beyoncé
Beyoncé's first solo recording was a feature on Jay - Z's ``'03 Bonnie & Clyde ''that was released in October 2002, peaking at number four on the U.S. Billboard
Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo
efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead
single,`` Crazy in Love'', featuring Jay - Z, became Beyoncé's first number - one single as a solo artist in the US. The single ``Baby Boy ''also reached number
one, and singles,`` Me, Myself and I'' and ``Naughty Girl '', both reached the top - five.
</item 19>

<item 20>
Beyoncé
A self-described "modern-day feminist", Beyoncé creates songs that are often characterized by themes of love, relationships, and monogamy, as well as female
sexuality and empowerment. On stage, her dynamic, highly choreographed performances have led to critics hailing her as one of the best entertainers in
contemporary popular music. Throughout a career spanning 19 years, she has sold over 118 million records as a solo artist, and a further 60 million with
Destiny's Child, making her one of the best-selling music artists of all time. She has won 20 Grammy Awards and is the most nominated woman in the award's
history. The Recording Industry Association of America recognized her as the Top Certified Artist in America during the 2000s decade. In 2009, Billboard named
her the Top Radio Songs Artist of the Decade, the Top Female Artist of the 2000s and their Artist of the Millennium in 2011. Time listed her among the 100 most
influential people in the world in 2013 and 2014. Forbes magazine also listed her as the most powerful female musician of 2015.
</item 20>
=== END ITEM id=5a5dec4babdcbde5 ===

=== ITEM id=9e2fc3c1a4f5eb1e ===
Gold sentences and facts:
Sentence 0: Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record producer Joel Diamond.
  Fact 0.0: Night Rocker is the debut studio album by David Hasselhoff.
  Fact 0.1: David Hasselhoff is an American actor.
  Fact 0.2: Night Rocker was released in January 1985 on Silver Blue Records.
  Fact 0.3: Night Rocker was produced by record producer Joel Diamond.
Sentence 1: Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28, 2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
  Fact 1.0: Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless.
  Fact 1.1: Snapper Foster has been an original character since the show's inception.
  Fact 1.2: William Gray Espy played Snapper Foster from March 26, 1973 to July 1975.
  Fact 1.3: David Hasselhoff played Snapper Foster from 1975 to May 1982.
  Fact 1.4: William Gray Espy briefly reprised Snapper Foster from February 28, 2003 to March 5, 2003.
  Fact 1.5: David Hasselhoff briefly reprised Snapper Foster from June 15 to 21, 2010.

Retrieved items:
<item 1>
Eric Forrester
Eric Forrester is a fictional character from the American CBS Daytime soap opera "The Bold and the Beautiful", played by John McCook. He made his debut screen
appearance on March 23, 1987, the show's first episode. The character appeared briefly on "The Young and the Restless" in 1993, 1995, 1996, 2005, 2008, 2013,
and 2017. McCook had also played Lance Prentiss from 1976 to 1980.
</item 1>

<item 2>
Jess Walton
Jess Walton (born February 18, 1949) is an American actress, best known for her role as Jill Abbott on the CBS soap opera, The Young and the Restless.
</item 2>

<item 3>
Bryton James
Bryton Eric McClure (born August 17, 1986), also credited as Bryton James and Bryton, is an American actor, voice artist and singer. As a child actor, he played
Richie Crawford on the ABC / CBS sitcom, Family Matters. He currently plays Devon Hamilton on the CBS soap opera The Young and the Restless.
</item 3>

<item 4>
Christel Khalil
Christel Khalil Christel Adnana Mina Khalil (1987 - 11 - 30) November 30, 1987 (age 30) Los Angeles, California Occupation Actress Years active 1993 -- present
Known for The Young and the Restless as Lily Winters (2002 -- present) Spouse (s) Stephen Hensley (m. 2008 -- 2011) Children
</item 4>

<item 5>
Scotty Grainger
Scott ``Scotty ''Grainger, Jr. is a fictional character from the CBS soap opera The Young and the Restless. He was played by actor Blair Redford from July 2005
until January 2006. In January 2017, Soap Opera Digest announced that Daniel Hall had been recast in the role.
</item 5>

<item 6>
Mishael Morgan
Marie - Charms Mishael Morgan (born July 15, 1986) known professionally as Mishael Morgan, is a Trinidadian - Canadian actress known for the role of Hilary
Curtis on CBS Daytime soap opera, The Young and the Restless.
</item 6>

<item 7>
Brandon Walker
Brandon Walker is a fictional character on the NBC soap opera Days of Our Lives. He was played by Matt Cedeño from 1999 to 2003 and again in 2004 and 2005. He
is Nicole and Taylor Walker's half - brother. His mother Fay Walker had an affair with Commander Abe Carver while she was married to Paul Mendez.
</item 7>

<item 8>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 8>

<item 9>
List of The Young and the Restless cast members
The Young and the Restless is an American television soap opera, created by William J. Bell and Lee Phillip Bell for CBS. It first aired on March 26, 1973. The
longest - running current cast member is Doug Davidson, who has portrayed private investigator Paul Williams since May 23, 1978. Jeanne Cooper, who portrayed
the soap opera's matriarch Katherine Chancellor, holds the record for the series' longest - running cast member, airing from November 1973 until her death in
May 2013. Melody Thomas Scott and Eric Braeden, who portray Nikki and Victor Newman, are the second and third longest - running cast members, having joined in
February 1979 and February 1980, respectively. Kate Linder has portrayed Esther Valentine since April 1982, and rounds out the series' top four longest -
running cast members. The following list is of cast members who are currently on the show: both main and recurring members, as well as those who are debuting,
departing or returning from the series.
</item 9>

<item 10>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 10>

<item 11>
Michael Baldwin
Michael Baldwin is a fictional character from the CBS soap opera "The Young and the Restless". The role is portrayed by Christian LeBlanc, originally from
November 26, 1991 to July 7, 1993, and again since April 25, 1997.
</item 11>

<item 12>
Alyvia Alyn Lind
Alyvia Alyn Lind is an American child actress. She is best known for roles of Faith Newman on the CBS daytime soap opera The Young and the Restless since 2011,
and young 9 - year - old Dolly Parton in the made - for - television movies Dolly Parton's Coat of Many Colors and Christmas of Many Colors: Circle of Love.
</item 12>

<item 13>
Paul Leyden
Paul Augustine Leyden (born 16 December 1972) is an Australian actor, producer and screenwriter. He is best known for playing the role of Simon Frasier on the
daytime soap opera As the World Turns. He played Simon in the 2009 mini series ``Maneater ''. He also had a brief stint on The Young and the Restless as``
Blake''.
</item 13>

<item 14>
Robert Adamson (actor)
Robert Gillespie Adamson IV (born July 11, 1985) is an American actor. He has portrayed the roles of Phil Sanders on the television series Hollywood Heights and
Charles Antoni on Lincoln Heights. He currently stars as Noah Newman on The Young and the Restless.
</item 14>

<item 15>
Snapper Foster
Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was
played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28,
2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
</item 15>

<item 16>
Luke Kleintank
Luke Kleintank (born May 18, 1990) is an American actor. He is best known for playing Noah Newman on The Young and the Restless and Joe Blake in The Man in the
High Castle.
</item 16>

<item 17>
Beau Kazer
Beau Kazer (May 22, 1951 -- December 30, 2014) was a Canadian actor who worked primarily on television. He was best known for his recurring role as Brock
Reynolds on the American soap opera The Young and the Restless.
</item 17>

<item 18>
The Young and the Restless
The Young and the Restless (often abbreviated as Y&R) is an American television soap opera created by William J. Bell and Lee Phillip Bell for CBS. The show is
set in a fictionalized version of Genoa City, Wisconsin. First broadcast on March 26, 1973, "The Young and the Restless" was originally broadcast as half-hour
episodes, five times a week. The show expanded to one-hour episodes on February 4, 1980. In 2006, the series began airing encore episodes weeknights on SOAPnet
until 2013, when it moved to TVGN (now Pop). As of July 1, 2013, Pop still airs the encore episodes on weeknights. The series is also syndicated
internationally.
</item 18>

<item 19>
Night Rocker
Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record
producer Joel Diamond.
</item 19>

<item 20>
Melissa Ordway
Melissa Pam Ordway Gaston (born March 31, 1983) is an American actress and model. She has modeled in many campaigns and acted in such films as 17 Again and on
television in Privileged. She currently portrays the character of Abby Newman on the drama series The Young and the Restless.
</item 20>
=== END ITEM id=9e2fc3c1a4f5eb1e ===

=== ITEM id=07d8c0c65054b446 ===
Gold sentences and facts:
Sentence 0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 0.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 0.1: Samuel Brannan was a San Francisco newspaper publisher and merchant.
  Fact 0.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 0.3: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 0.4: Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 1: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 1.0: Rio Linda High School is located in Rio Linda, Sacramento, CA.
  Fact 1.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 1.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 1.3: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 2: The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
  Fact 2.0: The climate of the United States varies due to differences in latitude and a range of geographic features, including mountains and deserts.
  Fact 2.1: West of the 100th meridian, much of the US is semi-arid to desert in the far southwestern US.
  Fact 2.2: West of the 100th meridian, the California coast has a Mediterranean climate.
  Fact 2.3: East of the 100th meridian, the climate is humid continental in the northern areas east through New England.
  Fact 2.4: East of the 100th meridian, the climate is humid subtropical in the Gulf and South Atlantic regions.
  Fact 2.5: Southern Florida is tropical.
  Fact 2.6: Hawaii is tropical.
  Fact 2.7: The US Virgin Islands are tropical.
  Fact 2.8: Higher-elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine.
  Fact 2.9: The West Coast areas in coastal Oregon and Washington have an oceanic climate.
  Fact 2.10: The state of Alaska, on the northwestern corner of the North American continent, is largely subarctic.
  Fact 2.11: The southeast of Alaska (the Alaska Panhandle), the southwestern peninsula, and the Aleutian Islands have a subpolar oceanic climate.
Sentence 3: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 3.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr.
  Fact 3.1: Sacramento was founded in 1848.
  Fact 3.2: Sacramento was founded around an embarcadero.
  Fact 3.3: John Sutter, Sr. constructed the embarcadero a few years prior to the founding of Sacramento.
  Fact 3.4: The embarcadero was at the confluence of the American and Sacramento Rivers.

Retrieved items:
<item 1>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 1>

<item 2>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 2>

<item 3>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 3>

<item 4>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 4>

<item 5>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 5>

<item 6>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 6>

<item 7>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 7>

<item 8>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 8>

<item 9>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 9>

<item 10>
Climate of the United States
The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th
meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the
climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is
tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The
West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is
largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
</item 10>
=== END ITEM id=07d8c0c65054b446 ===

=== ITEM id=bcd63a955b56b2fe ===
Gold sentences and facts:
Sentence 0: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
  Fact 0.0: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity.
  Fact 0.1: The Catholic Church has fused some aspects of local culture into its services.
  Fact 0.2: The singing of hymns during services has developed into a local and traditional way of singing in Sesotho, the indigenous language, as well as English.
  Fact 0.3: The local way of singing hymns is a repetitive call and response style.
  Fact 0.4: In addition, priests are seen dressed in local dress during services.
Sentence 1: Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her role in helping to define Protestant family life and setting the tone for clergy marriages.
  Fact 1.0: Katharina von Bora (29 January 1499 – 20 December 1552), after her wedding known as Katharina Luther, was the wife of Martin Luther.
  Fact 1.1: Katharina von Bora is also referred to as "die Lutherin" ("the Lutheress").
  Fact 1.2: Martin Luther was a German reformer and a seminal figure of the Protestant Reformation.
  Fact 1.3: Beyond what is found in the writings of Luther and some of his contemporaries, little is known about Katharina von Bora.
  Fact 1.4: Katharina von Bora is often considered one of the most important participants in the Reformation.
  Fact 1.5: Katharina von Bora helped define Protestant family life.
  Fact 1.6: Katharina von Bora set the tone for clergy marriages.
Sentence 2: Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined" (i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin. Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%) and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
  Fact 2.0: Christianity is the predominant religion in New Zealand.
  Fact 2.1: New Zealand's society is among the most secular in the world.
  Fact 2.2: In the 2013 census, 55.0% of the New Zealand population identified with one or more religions.
  Fact 2.3: In the 2013 census, 49.0% of the New Zealand population identified as Christians.
  Fact 2.4: In the 2013 census, 41.9% of the population indicated that they had no religion.
  Fact 2.5: Roman Catholicism is a main Christian denomination in New Zealand, with 12.6% of adherents.
  Fact 2.6: Anglicanism is a main Christian denomination in New Zealand, with 11.8% of adherents.
  Fact 2.7: Presbyterianism is a main Christian denomination in New Zealand, with 8.5% of adherents.
  Fact 2.8: "Christian not further defined" (people identifying as Christian but not stating the denomination) accounts for 5.5% of the population.
  Fact 2.9: The Māori-based Ringatū and Rātana religions (1.4%) are Christian in origin.
  Fact 2.10: Immigration and demographic change in recent decades has contributed to the growth of minority religions.
  Fact 2.11: Hinduism is a minority religion in New Zealand, with 2.1% of the population.
  Fact 2.12: Buddhism is a minority religion in New Zealand, with 1.5% of the population.
  Fact 2.13: Islam is a minority religion in New Zealand, with 1.2% of the population.
  Fact 2.14: Sikhism is a minority religion in New Zealand, with 0.5% of the population.
  Fact 2.15: The Auckland Region exhibited the greatest religious diversity.
Sentence 3: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 3.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 3.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 3.2: Luther began by criticising the sale of indulgences.
  Fact 3.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 3.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 3.5: The Protestant Reformation came to incorporate complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 3.6: The Protestant Reformation came to incorporate the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 3.7: The core motivation behind the Reformation's changes was theological.
  Fact 3.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 3.9: Many other factors played a part in the Reformation, including the Western Schism that eroded loyalty to the Papacy.
  Fact 3.10: Many other factors played a part in the Reformation, including the perceived corruption of the Roman Curia.
  Fact 3.11: Many other factors played a part in the Reformation, including the impact of humanism.
  Fact 3.12: Many other factors played a part in the Reformation, including the new learning of the Renaissance that questioned much traditional thought.

Retrieved items:
<item 1>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 1>

<item 2>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 2>

<item 3>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 3>

<item 4>
Frederic Jones
Frederic Jones (1832 – 8 September 1890) was a New Zealand politician. Originally from England, he settled in the colony in 1863 for health reasons.
</item 4>

<item 5>
Baptists
During the Protestant Reformation, the Church of England (Anglicans) separated from the Roman Catholic Church. There were some Christians who were not content
with the achievements of the mainstream Protestant Reformation. There also were Christians who were disappointed that the Church of England had not made
corrections of what some considered to be errors and abuses. Of those most critical of the Church's direction, some chose to stay and try to make constructive
changes from within the Anglican Church. They became known as "Puritans" and are described by Gourley as cousins of the English Separatists. Others decided they
must leave the Church because of their dissatisfaction and became known as the Separatists.
</item 5>

<item 6>
David Bowden
Bowden was born in England, educated at Newcastle Boys' High School and ordained in 1960. He began his ordained ministry with curacies in Armidale and West
Tamworth. He was the incumbent at Warialda, Savona (New York, United States), Berkeley (California), Glen Innes and Terrigal. He was Archdeacon of the Central
Coast from 1985 to 1992; and of Newcastle until his ordination to the episcopate.
</item 6>

<item 7>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 7>

<item 8>
Demographics of New Zealand
Age structure 0 -- 14 years 19.6% 15 -- 64 years 65.5% 65 and over 14.9% Sex ratio Total 0.97 males / female Under 15 1.05 males / female 15 -- 64 years 0.97
males / female 65 and over 0.87 males / female Nationality Nationality New Zealander Major ethnic European 74.0% Minor ethnic Māori 14.9% Asian 11.8% Pacific
peoples 7.4% Language Official English 96.1% Māori 3.7% New Zealand Sign Language 0.5%
</item 8>

<item 9>
Dutch Reformed Church
The Dutch Reformed Church (in Dutch: Nederlandse Hervormde Kerk or NHK) was the largest Christian denomination in the Netherlands from the onset of the
Protestant Reformation until 1930. It was the foremost Protestant denomination, and -- since 1892 -- one of the two major Reformed denominations along with the
Reformed Churches in the Netherlands.
</item 9>

<item 10>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 10>
=== END ITEM id=bcd63a955b56b2fe ===
