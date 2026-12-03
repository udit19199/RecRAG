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

=== ITEM id=a0fa6f9dcbdb31c6 ===
Gold sentences and facts:
Sentence 0: Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
  Fact 0.0: Tracks include Tucson Raceway Park and Rillito Downs.
  Fact 0.1: Tucson Raceway Park hosts NASCAR-sanctioned auto racing events.
  Fact 0.2: Tucson Raceway Park is one of only two asphalt short tracks in Arizona.
  Fact 0.3: Rillito Downs is an in-town destination on weekends in January and February each year.
  Fact 0.4: Rillito Downs is a historic track.
  Fact 0.5: Rillito Downs held the first organized quarter horse races in the world.
  Fact 0.6: Rillito Downs still holds quarter horse races.
  Fact 0.7: The Rillito Downs racetrack is threatened by development.
  Fact 0.8: The Moltacqua racetrack was another historic horse racetrack.
  Fact 0.9: The Moltacqua racetrack was located on what is now Sabino Canyon Road and Vactor Ranch Trail.
  Fact 0.10: The Moltacqua racetrack no longer exists.
Sentence 1: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 1.0: Pima County Natural Resources, Parks and Recreation is an agency within Pima County, Arizona.
  Fact 1.1: Pima County Natural Resources, Parks and Recreation manages the natural resources of Pima County.
  Fact 1.2: Pima County Natural Resources, Parks and Recreation manages the parks of Pima County.
  Fact 1.3: Pima County Natural Resources, Parks and Recreation manages the recreation offerings of Pima County.
  Fact 1.4: Pima County includes Tucson, AZ.
Sentence 2: Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
  Fact 2.0: Helvetia is a populated place in Pima County, Arizona.
  Fact 2.1: Helvetia was settled in 1891.
  Fact 2.2: Helvetia was abandoned in the early 1920s.
  Fact 2.3: Helvetia is an ancient name for Switzerland.

Retrieved items:
<item 1>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 1>

<item 2>
Weber City, Virginia
Weber City is an incorporated town in Scott County, Virginia, United States. The population was 1,327 at the 2010 census. It is part of the Kingsport–Bristol
(TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as
the "Tri-Cities" region.
</item 2>

<item 3>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 3>

<item 4>
Saint Helena
Sports played on the island include football, cricket, volleyball, tennis, golf, motocross, shooting sports and yachting. Saint Helena has sent teams to a
number of Commonwealth Games. Saint Helena is a member of the International Island Games Association. The Saint Helena cricket team made its debut in
international cricket in Division Three of the African region of the World Cricket League in 2011.
</item 4>

<item 5>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 5>

<item 6>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 6>

<item 7>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 7>

<item 8>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 8>

<item 9>
Hayneville, Alabama
Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city
is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally
reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the
largest town in the county at the time.
</item 9>

<item 10>
List of NASCAR Manufacturers' champions
In the 60 seasons the Championship has been awarded, only nine different manufacturers have won it. Chevrolet has been the most successful, with 39 titles. The
second most successful is Ford, with 15 titles.
</item 10>

<item 11>
Hillsboro, Wisconsin
Hillsboro is a city in Vernon County, Wisconsin, United States. The population was 1,417 at the 2010 census. The city is located within the Town of Hillsboro.
Hillsboro is known as the Czech Capital of Wisconsin.
</item 11>

<item 12>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 12>

<item 13>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 13>

<item 14>
Helvetia, Arizona
Helvetia is a populated place in Pima County, Arizona, that was settled in 1891 and abandoned in the early 1920s. Helvetia is an ancient name for Switzerland.
</item 14>

<item 15>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 15>

<item 16>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 16>

<item 17>
Sno*Drift
Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally
America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering
both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
</item 17>

<item 18>
Devil's Courthouse
Devil's Courthouse is a mountain in the Appalachian Mountains of western North Carolina in the United States of America. The mountain is located at the Western
edge of the Pisgah National Forest about 10 miles (16 kilometers) northwest of Brevard and 28 miles (45 kilometers) southwest of Asheville. Located at milepost
422.4 (kilometer 679.8 km) of the Blue Ridge Parkway, the Devil's Courthouse has a moderate/strenuous trail climbing a half mile to its peak where panoramic
views can be seen.
</item 18>

<item 19>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 19>

<item 20>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 20>
=== END ITEM id=a0fa6f9dcbdb31c6 ===

=== ITEM id=b9643bf3f433869c ===
Gold sentences and facts:
Sentence 0: "Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
  Fact 0.0: 'Addicted' is Ace Young's second single.
  Fact 0.1: 'Addicted' came after Ace Young's 2006 song 'Scattered'.
  Fact 0.2: 'Addicted' is the first and only single from Ace Young's self-titled 2008 CD.
  Fact 0.3: 'Addicted' was written by Desmond Child and Andreas Carlsson.
  Fact 0.4: Andreas Carlsson was part of the team who wrote for the Backstreet Boys.
  Fact 0.5: 'Addicted' was produced by Desmond Child.
Sentence 1: Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up Diana DeGarmo on stage – which she accepted.
  Fact 1.0: Phillips became the winner.
  Fact 1.1: Phillips beat Sanchez.
  Fact 1.2: Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up Diana DeGarmo on stage.
  Fact 1.3: Diana DeGarmo accepted Ace Young's proposal.

Retrieved items:
<item 1>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 1>

<item 2>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 2>

<item 3>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 3>

<item 4>
American Idol
American Idol has traditionally released studio recordings of contestants' performances as well as the winner's coronation single for sale. For the first five
seasons, the recordings were released as a compilation album at the end of the season. All five of these albums reached the top ten in Billboard 200 which made
then American Idol the most successful soundtrack franchise of any motion picture or television program. Starting late in season five, individual performances
were released during the season as digital downloads, initially from the American Idol official website only. In season seven the live performances and studio
recordings were made available during the season from iTunes when it joined as a sponsor. In Season ten the weekly studio recordings were also released as
compilation digital album straight after performance night.
</item 4>

<item 5>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 5>

<item 6>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 6>

<item 7>
Addicted (Ace Young song)
"Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was
written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
</item 7>

<item 8>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 8>

<item 9>
American Idol
Idol Gives Back is a special charity event started in season six featuring performances by celebrities and various fund-raising initiatives. This event was also
held in seasons seven and nine and has raised nearly $185 million in total.
</item 9>

<item 10>
America's Got Talent
During the live shows, a group of acts ranging from only a Top 20 (season two), to as many as 60, compete for viewers' and judges' votes. In the first season,
the judges could not end an act's performance, but could either ``check ''or`` X'' the performance during their critique. Since season two (2007), judges have
been able to end an act's performance early, and the ``check ''was removed. Generally, acts each perform first in a live round consisting of a series of
quarterfinals. In seasons with YouTube auditions, the round of live judging of YouTube finalists takes place then, as part of these quarterfinals. Then there
may be additional shows for`` Wild Card'' acts -- acts that one or more of the judges select to be given one more chance for audience vote despite previous
elimination. From these shows, the existing group is narrowed through votes by the public and / or the judges (depending on the season).
</item 10>
=== END ITEM id=b9643bf3f433869c ===
